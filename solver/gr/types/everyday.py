"""Everyday tasks: derivatives, limits, Taylor series, simplifying, factorising, expanding and solving equations.

Each answer from SymPy or Maxima is checked numerically, by a method that does not use either of them:
  derivative  numerical differentiation at sample points; confirmed by differentiation along a small circle
  limit       numerical limit (Richardson extrapolation); confirmed with points approaching exponentially
  taylor      Taylor coefficients computed numerically; confirmed along a small circle
  simplify    equal values at sample points; confirmed by SymPy proving the difference is zero
  solve       every solution put back into the equations; for one polynomial equation, confirmed that no root is missing
"""
import itertools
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
from ..sample import signed, spanned, values
from .integral import FAIL, _commas, _conditions, _num

DPS = 30
WORDS = {'diff': 'derivative', 'derivative': 'derivative', 'differentiate': 'derivative', 'd': 'derivative',
         'limit': 'limit', 'lim': 'limit', 'taylor': 'taylor', 'series': 'taylor', 'simplify': 'simplify',
         'factor': 'factor', 'factorise': 'factor', 'factorize': 'factor', 'expand': 'expand', 'solve': 'solve'}
ENGINES = ['sympy', 'maxima']
TASKS = ('derivative', 'limit', 'taylor', 'simplify', 'factor', 'expand', 'solve')
NOUN = {'derivative': 'derivative', 'limit': 'limit', 'taylor': 'Taylor series', 'simplify': 'simpler form', 'factor': 'factorisation',
        'expand': 'expansion', 'solve': 'solution'}


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*([A-Za-z]+)\s*\((.*)\)\s*$', body, re.S)
    if not m or m[1].lower() not in WORDS:
        return None
    task, P = WORDS[m[1].lower()], _commas(m[2])
    if task == 'derivative':
        from .diffs import ours
        if ours(t):                                  # at a point, by a parameter, by an equation, or for every n (diffs.py)
            return None
    if task == 'taylor' and len(P) == 6:                 # taylor(f, x, a, y, b, n): two variables (series2.py)
        return None
    cs, whole = _conditions(words)
    if task == 'solve' and P:
        if '!=' in P[0] or '≠' in P[0]:
            raise Bad('please type an equation with =, or an inequality with <, >, <= or >=')
        from .inequality import is_one, problem
        if is_one(P[0]):
            return problem(P, _commas, cs, whole, t)
        return solve_problem(P, cs, whole, t)
    if task in ('simplify', 'factor', 'expand'):
        if len(P) != 1:
            raise Bad('please type %s(expression)' % m[1])
        plain.DIVISORS.clear()
        e = plain.read(P[0])
        gone = plain.divisors(e.free_symbols | set().union(*[q.free_symbols for q in plain.DIVISORS]), [e])
        new, assumed, _ = settle([e] + gone + [c.lhs + c.rhs for c in cs], list(cs), set(whole), None)
        return Problem(task, t, dict(e=e.xreplace(new), gone=[g.xreplace(new) for g in gone]), [new[k] for k in sorted(new, key=str)], _fix(cs, new), assumed)
    plain.DIVISORS.clear()
    f = plain.read(P[0]) if P else None
    gone = plain.divisors(f.free_symbols | set().union(*[q.free_symbols for q in plain.DIVISORS]), [f]) if f is not None else []
    x = plain.read(P[1]) if len(P) > 1 else _only(f)
    if not x.is_Symbol:
        raise Bad('the variable must be a letter')
    if task == 'derivative':
        n = int(plain.read(P[2])) if len(P) > 2 else 1
        if len(P) > 3 or not 1 <= n <= 12:
            raise Bad('please type diff(f, x) or diff(f, x, n) with n from 1 to 12')
        extra = dict(n=n)
    elif task == 'limit':
        if len(P) not in (3, 4):
            raise Bad('please type limit(f, x, a), or limit(f, x, a, +) from one side')
        side = P[3].strip().strip('\'"') if len(P) == 4 else '+-'
        if side not in ('+', '-', '+-'):
            raise Bad('the side of a limit is + or -')
        extra = dict(a=plain.read(P[2]), side=side)
    else:
        if len(P) not in (3, 4):
            raise Bad('please type taylor(f, x, a, n): the series about a, up to the power n')
        n = int(plain.read(P[3])) if len(P) == 4 else 5
        if not 0 <= n <= 20:
            raise Bad('the order must be from 0 to 20')
        extra = dict(a=plain.read(P[2]), n=n)
    a = extra.get('a', sp.Integer(0))
    if x in sp.sympify(a).free_symbols:
        raise Bad('the point contains the variable')
    gone = [g for g in gone if task == 'derivative' and g.free_symbols <= f.free_symbols | {x}]
    new, assumed, _ = settle([f, a] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    if 'a' in extra:
        extra['a'] = sp.sympify(extra['a']).xreplace(S)
    return Problem(task, t, dict(f=f.xreplace(S), x=X, gone=[g.xreplace(S) for g in gone], **extra), [new[k] for k in sorted(new, key=str)], _fix(cs, S), assumed)


def _only(f):
    s = sorted(f.free_symbols, key=str) if f is not None else []
    if len(s) != 1:
        raise Bad('please say which letter is the variable')
    return s[0]


def _fix(cs, S):
    return [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]


def solve_problem(P, cs, whole, t):
    """solve(eq, x)  or  solve([eq1, eq2], [x, y]); an equation without = means  = 0."""
    if len(P) == 1 and not P[0].strip().startswith(('[', '{')):          # solve(x^2=4): only one letter
        names = sorted(set().union(*[plain.read(q).free_symbols for q in P[0].split('=') if q.strip()]), key=str)
        P = P + [str(names[0])] if len(names) == 1 else P
    if len(P) != 2:
        raise Bad('please type solve(equation, x), or solve([eq1, eq2], [x, y])')
    strip = lambda q: q.strip()[1:-1] if q.strip()[:1] in '[{' else q
    eqs = []
    plain.DIVISORS.clear()
    for q in _commas(strip(P[0])):
        sides = q.split('=')
        if len(sides) > 2:
            raise Bad('one = per equation, please')
        e = plain.read(sides[0]) - (plain.read(sides[1]) if len(sides) == 2 else 0)
        eqs.append(e)
    divided = list(plain.DIVISORS)
    xs = [plain.read(q) for q in _commas(strip(P[1]))]
    if not all(x.is_Symbol for x in xs) or len(set(xs)) != len(xs):
        raise Bad('the unknowns must be different letters')
    if not 1 <= len(eqs) <= 6:
        raise Bad('from one to six equations, please')
    new, assumed, _ = settle(eqs + [c.lhs + c.rhs for c in cs], list(cs), set(whole), None)
    for x in xs:                                     # the unknowns may be any complex number unless the conditions say otherwise
        if x in new and not any(x in c.free_symbols for c in cs):
            assumed = [c for c in assumed if x.name not in {q.name for q in c.free_symbols}]
            new[x] = sp.Symbol(x.name)
    X = [new.get(x, x) for x in xs]
    letters = [new[k] for k in sorted(new, key=str) if new[k] not in X]
    plain.DIVISORS[:] = divided
    gone = [g.xreplace(new) for g in plain.divisors(xs, eqs)]
    return Problem('solve', t, dict(eqs=[e.xreplace(new) for e in eqs], xs=X, gone=gone), letters, _fix(cs, new), assumed)


# --- how problems are shown

def show(p):
    d = p.data
    L = lambda e: sp.latex(e, ln_notation=True)
    if p.type == 'derivative':
        n = d['n']
        return r'\frac{\mathrm{d}%s}{\mathrm{d}%s%s}\left(%s\right)' % ('^{%d}' % n if n > 1 else '', L(d['x']), '^{%d}' % n if n > 1 else '', L(d['f']))
    if p.type == 'limit':
        side = {'+': '^{+}', '-': '^{-}'}.get(d['side'], '')
        return r'\lim_{%s\to %s%s} %s' % (L(d['x']), L(d['a']), side, L(d['f']))
    if p.type == 'taylor':
        h = L(d['x']) if d['a'] == 0 else r'\left(%s\right)' % L(d['x'] - d['a'])
        return r'%s\ \text{about}\ %s=%s,\ \text{up to}\ %s^{%d}' % (L(d['f']), L(d['x']), L(d['a']), h, d['n'])
    if p.type in ('simplify', 'factor', 'expand'):
        return L(d['e'])
    eqs = r',\quad '.join('%s = 0' % L(e) for e in d['eqs'])
    return r'%s\ \text{for}\ %s' % (eqs, ', '.join(L(x) for x in d['xs']))


def describe(p, a, v):
    """What the page needs beyond the common fields: the whole statement, what the check did, the sample table's headings."""
    d, L = p.data, (lambda e: sp.latex(e, ln_notation=True))
    out = dict(noun=NOUN[p.type], found='Found')
    if a is not None:
        if p.type == 'derivative' and d.get('gone'):
            from ..fns import to_sympy
            S = [z for g in d['gone'] for z in sp.solve(to_sympy(g), d['x']) if z.is_real is not False]
            if S:
                out['more'] = ['Not at $%s$, where the function as it was typed has no value' % ',\\ '.join('%s = %s' % (L(d['x']), L(z)) for z in dict.fromkeys(S))]
        if p.type == 'taylor':
            h = L(d['x']) if d['a'] == 0 else r'\left(%s\right)' % L(d['x'] - d['a'])
            out['statement'] = r'%s = %s + O\left(%s^{%d}\right)' % (L(d['f']), L(a.value), h, d['n'] + 1)
        elif p.type == 'solve':
            xs = d['xs']
            S = list(a.value.args) if isinstance(a.value, sp.FiniteSet) else [a.value]
            from ..roots import counter
            if len(xs) == 1 and all(z.is_number and z.is_real for z in S):
                S.sort(key=lambda z: float(sp.N(z)))
            more = r',\ \dots' if any(str(q).startswith(('Only the solutions between', 'Only the solutions with')) for q in a.steps) else ''
            own = {z: counter(z, set(p.letters) | set(xs)) if len(xs) == 1 else None for z in S}
            n = next((c for c in own.values() if c is not None), None)
            if n is not None and any(c is not None and (c != n or c.is_nonzero or c.is_nonnegative) for c in own.values()):      # not every whole number counts
                from ..inside import RANGE, kind_of
                S = sorted(S, key=lambda z: own[z] is not None)
                groups = {}
                for z in S:
                    groups.setdefault(own[z] and kind_of(own[z]), []).append(z)
                out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), r';\quad '.join(
                    r',\ '.join('%s %s %s' % (L(xs[0]), r'\approx' if z.has(sp.Float) else '=', written(z, own[z])) for z in Z) + (r'\quad (%s = %s)' % (L(n), RANGE[k]) if k else '') for k, Z in groups.items()))
            elif len(xs) == 1:
                out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), r',\ '.join('%s %s %s' % (L(xs[0]), r'\approx' if z.has(sp.Float) else '=', written(z, n)) for z in S)) + (
                    r'\quad (%s = 0, \pm 1, \pm 2, \dots)' % L(n) if n is not None else more)
            else:
                out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), r';\ '.join(
                    r'\left(%s\right) = \left(%s\right)' % (', '.join(L(x) for x in xs), ', '.join(L(z) for z in s.args)) for s in S))
    out['check'] = {
        'derivative': ('The answer equals the derivative computed numerically from the function.', ['Numerical derivative', 'This answer']),
        'limit': ('The answer equals the limit computed numerically, from both sides where that applies.', ['Numerical limit', 'This answer']),
        'taylor': ('The coefficients equal Taylor coefficients computed numerically from the function.', ['Numerical coefficients', 'This answer']),
        'simplify': ('The answer has the same value as the expression.', ['The expression', 'This answer']),
        'factor': ('The product has the same value as the expression.', ['The expression', 'This answer']),
        'expand': ('The expansion has the same value as the expression.', ['The expression', 'This answer']),
        'solve': ('Every solution satisfies every equation when put back.', ['Largest leftover, relative to the terms', ''])}[p.type]
    out['check'], out['columns'] = out['check'][0] + (' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else ''), out['check'][1]
    if v and v.note and v.level in ('yes', 'twice'):
        out['note'] = v.note
    return out


def written(z, n):
    """A solution for the page: pi/6 + 2 pi n with the fixed part first, and numbers to 12 digits."""
    L = lambda e: sp.latex(e.xreplace({q: sp.Float(q, 12) for q in e.atoms(sp.Float)}), ln_notation=True)
    if n is None or not z.has(n):
        return L(z)
    if sp.diff(z, n).has(n):                                # sqrt(pi) sqrt(n) as one root
        R = [t for t in sp.Mul.make_args(z) if t.is_Pow and t.exp == sp.S.Half]
        if len(R) > 1:
            inner, rest = sp.Mul(*[t.base for t in R]), sp.Mul(*[t for t in sp.Mul.make_args(z) if t not in R])
            return '%s\\sqrt{%s}' % ({1: '', -1: '- '}.get(rest, L(rest)), L(inner))
        return L(z)
    from ..worked_roots import apart
    a, T = apart(z, n)
    step = L(T * n)
    return step if a == 0 else '%s%s%s' % (L(a), ' - ' if step.startswith('-') else ' + ', step.lstrip('- '))


# --- checking

class Base:
    NEEDED = 3

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done, self.trouble, self.divergent = [], [], 0

    def points(self, extra=(), more=()):
        """Sample values of the letters (and of more, such as the variable)."""
        tests = []
        for c in extra:
            try:
                tests.append(cond(c))
            except CannotEvaluate:
                pass
        n = 25 if self.p.letters or more else 1                      # nothing to vary: once is enough
        for i in range(n + (30 if n > 1 else 0)):                     # then smaller values, for asin(2x) near 0
            v = values(list(self.p.letters) + list(more), self.conds + list(extra), self.rng, whole=self.ints,
                       spread=None if i < n else sp.Rational(1, 10 if i < n + 20 else 40))
            if v is None:
                return
            try:
                if all(t(_num(v)) for t in tests):
                    yield v
            except FAIL:
                continue

    def prepare(self, n=3):
        return []

    def check(self, ans, quick=False):
        self.answer = ans.value
        good, need = [], 1 if quick else self.NEEDED
        for v in self.points(ans.conditions, self.more()):
            try:
                with mp.workdps(DPS), limit(6):
                    y, r = self.compare(ans.value, v)
            except TimeUp:
                continue
            except FAIL:
                continue
            if y is None:
                continue
            if not close(y, r):
                return Verdict('wrong', self.differ, good + [(v, y, r)])
            good.append((v, y, r))
            if len(good) >= need or not self.p.letters and not self.more():
                break
        if len(good) < need and (self.p.letters or self.more() or not good):
            return Verdict('no', (self.trouble or ['too few test values'])[-1], good)
        if not quick:
            both = signed(list(self.p.letters) + list(self.more()), self.conds + list(ans.conditions), self.rng, self.ints, good)
            for v in itertools.chain(both, spanned(list(self.p.letters) + list(self.more()), self.conds + list(ans.conditions), self.rng, self.ints, good)):
                try:
                    with mp.workdps(DPS), limit(4):
                        y, r = self.compare(ans.value, v)
                except (TimeUp,) + FAIL:
                    continue
                if y is None:
                    continue
                if not close(y, r):
                    return Verdict('wrong', self.differ, good + [(v, y, r)])
                good.append((v, y, r))
        return Verdict('yes', '', good)

    def more(self):
        return ()

    def confirm(self, verdict, seconds=6):
        return verdict


def size(e):
    """How complicated an expression looks: operations, then divisions, then length."""
    return sp.count_ops(e), len([t for t in sp.preorder_traversal(e) if t.is_Pow and t.exp.is_negative]), len(str(e))


def close(y, r, tol=mp.mpf('1e-10')):
    if isinstance(y, (list, tuple)):
        return len(y) == len(r) and all(close(a, b, tol) for a, b in zip(y, r))
    if y in (mp.inf, -mp.inf) or r in (mp.inf, -mp.inf):
        return y == r
    return abs(y - r) <= tol * max(abs(y), abs(r), mp.mpf('1e-12'))


def at(e, v):
    return mp.mpmathify(build(e)(v))


class Derivative(Base):
    differ = 'the numbers differ from a numerical derivative'

    def more(self):
        return (self.p.data['x'],)

    def compare(self, ans, v, method='step'):
        d = self.p.data
        n, x = _num(v), d['x']
        F = build(d['f'])
        g = lambda t: F({**n, x: t})
        y = mp.diff(g, n[x], d['n']) if method == 'step' else mp.diff(g, n[x], d['n'], method='quad', radius=mp.mpf('0.05'))
        if not mp.isfinite(y) or isinstance(y, mp.mpc) and abs(y.imag) > 1e-15 * abs(y):
            return None, None
        return y, at(ans, n)

    def confirm(self, verdict, seconds=6):
        if self.p.data['f'].has(sp.Abs, sp.sign, sp.Max, sp.Min, sp.floor, sp.ceiling, sp.Heaviside):
            return verdict                              # no derivative in the complex plane
        for v, _, r in verdict.samples[:2]:
            try:
                with limit(seconds), mp.workdps(DPS):
                    y, _ = self.compare(self.answer, v, 'quad')
            except (TimeUp,) + FAIL:
                continue
            if y is None:
                continue
            if close(y, r, mp.mpf('1e-8')):
                verdict.level, verdict.second = 'twice', 'differentiation along a small circle'
            else:
                verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
            return verdict
        return verdict


class Limit(Base):
    """mpmath's extrapolated limit; where it fails (slow, logarithmic approach), points ever closer must approach the answer."""
    differ = 'the number differs from a numerical limit'

    def walk(self, n, side):
        """g(k) for the variable approaching the point as k grows."""
        d = self.p.data
        x, F = d['x'], build(d['f'])
        if d['a'] in (sp.oo, -sp.oo):
            sign = 1 if d['a'] == sp.oo else -1
            return lambda k: F({**n, x: sign * k})
        a = at(d['a'], n)
        return (lambda k: F({**n, x: a + 1 / k})) if side == '+' else (lambda k: F({**n, x: a - 1 / k}))

    def sides(self):
        d = self.p.data
        both = [d['side']] if d['side'] in '+-' and len(d['side']) == 1 else ['+'] if d['a'] in (sp.oo, -sp.oo) else ['+', '-']
        if len(both) == 2:                                   # cot(x)^(1/ln x) at 0 is real only for x > 0: the limit is from that side
            real = [q for q in both if self.real_side(q)]
            if len(real) == 1:
                return real
        return both

    def real_side(self, side):
        """Is f real just beside the point on this side (letters at a sample value)?"""
        n = {q: mp.mpf('1.3') for q in self.p.letters}
        try:
            with mp.workdps(30):
                g = self.walk(n, side)
                ys = [mp.mpmathify(g(mp.mpf(10)**j * mp.sqrt(2))) for j in (3, 5, 7)]
        except FAIL:
            return False
        return any(mp.isfinite(y) and abs(mp.im(y)) <= mp.mpf('1e-15') * max(1, abs(y)) for y in ys)

    def approaches(self, g, L):
        """Values at k = 10^2 ... 10^64 approach L, and end close to it."""
        with mp.workdps(420):
            ys = [mp.mpmathify(g(mp.mpf(10)**j)) for j in (2, 4, 8, 16, 32, 64)]
        if not all(mp.isfinite(y) for y in ys):
            return None
        if L in (mp.inf, -mp.inf):
            s = 1 if L == mp.inf else -1
            grow = [s * mp.re(y) for y in ys]
            ok = all(b > a for a, b in zip(grow, grow[1:])) and grow[-1] > 1e6 and abs(mp.im(ys[-1])) < 1e-20 * abs(ys[-1])
            return ok
        e = [abs(y - L) for y in ys]
        if e[-1] <= mp.mpf('1e-6') * max(1, abs(L)) and e[-1] < e[0] / 100 and all(b <= a * 1.0001 or b < mp.mpf('1e-12') * max(1, abs(L)) for a, b in zip(e[2:], e[3:])):
            return True
        if e[-1] > mp.mpf('1e-3') * max(1, abs(L)) and abs(e[-1] - e[-2]) < e[-1] / 10:
            return False                    # settled, and not at L
        return None

    def settles(self, n, side, L):
        """Do the values come close to L along every path? sin(pi x) is 0 at every whole number, where mpmath's limit and
        approaches() look, so here each distance is tried at ten irrational multiples. True, False, or None: cannot say."""
        def values(J, dps):
            with mp.workdps(dps):
                g = self.walk(n, side)
                return [[mp.mpmathify(g(mp.mpf(10)**j * mp.sqrt(q))) for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)] for j in J]
        for J in ((8, 16, 32, 64), (2, 4, 8, 16)):             # cos x - 1 + x^2/2 loses 256 digits at 10^-64: closer in if it must be
            A, B = values(J, 420), values(J, 700)
            if all(mp.isfinite(y) for ys in A + B for y in ys) and all(abs(a - b) <= mp.mpf('1e-20') * abs(b) or a == b for p, q in zip(A, B) for a, b in zip(p, q)):
                break
        else:
            return None
        with mp.workdps(60):
            far = [[mp.re(y) for y in ys] if L in (mp.inf, -mp.inf) else [abs(y - L) for y in ys] for ys in B]
            if L in (mp.inf, -mp.inf):
                s = 1 if L == mp.inf else -1
                low = [min(s * y for y in ys) for ys in far]
                return low[-1] > low[0] and low[-1] > 0
            worst = [max(ys) for ys in far]
            if worst[-1] <= mp.mpf('1e-6') * max(1, abs(L)):
                return True
            return worst[-1] < worst[0] / mp.mpf('1.5') and all(b < a for a, b in zip(worst, worst[1:]))      # slow, like 1/ln x

    def lossless(self, n, side, J):
        """Is nothing lost to rounding at the points 10^j? Large numbers may cancel in a sum, and a small one may vanish beside a larger:
        1 + 1/x becomes 1, and (1 + 1/x)^x with it. Then the values far out say nothing."""
        x, f = self.p.data['x'], self.p.data['f']
        sums = [[build(t) for t in (s, *s.args)] for s in f.atoms(sp.Add) if s.has(x)]
        inner = [build(q) for q in sp.preorder_traversal(f) if isinstance(q, sp.Expr) and q.args and q.has(x)]
        grow = []                                            # e^x at 10^(10^5) cannot be calculated; the innermost come first
        for q in sp.postorder_traversal(f):
            if isinstance(q, sp.Pow) and q.exp.has(x):
                grow.append(build(q.exp if q.base == sp.E else q.exp * sp.log(sp.Abs(q.base))))
            elif isinstance(q, sp.Function) and q.has(x) and not isinstance(q, (sp.log, sp.atan, sp.Abs, sp.sign)):
                grow += [build(z) for z in q.args if z.has(x)]
        a, s = self.p.data['a'], -1 if side == '-' or self.p.data['a'] == -sp.oo else 1
        with mp.workdps(40):
            for j in J:
                t = {**n, x: s * mp.mpf(10)**j if a in (sp.oo, -sp.oo) else s / mp.mpf(10)**j}
                if any(not abs(q(t)) < 1e6 for q in grow) or any(abs(q(t) - 1) < mp.mpf('1e-30') for q in inner):
                    return False
                for whole, *parts in sums:
                    P = [abs(q(t)) for q in parts]
                    if any(0 < q < mp.mpf('1e-30') * max(P) for q in P):
                        return False
                    if abs(whole(t)) < mp.mpf('1e-10') * max(abs(q(t)) for q in parts):
                        return False
        return True

    def crawls(self, n, side, L):
        """Functions like ln x / x^(1/100), which first run the wrong way: values at 10^(10^2) ... 10^(10^7), where nothing cancels."""
        d = self.p.data
        if d['a'] not in (0, sp.oo, -sp.oo) or d['f'].has(sp.sin, sp.cos, sp.tan, sp.cot, sp.floor):
            return False
        M = (3, 4, 5, 6, 7)
        if not self.lossless(n, side, [mp.mpf(10)**m for m in M]):
            return False
        with mp.workdps(40):
            g = self.walk(n, side)
            Y = [[mp.re(mp.mpmathify(g(mp.mpf(10)**(mp.mpf(10)**m * c)))) for c in (1, mp.sqrt(2), mp.sqrt(7))] for m in M]
            if not mp.isfinite(L):
                low = [min(y if L > 0 else -y for y in ys) for ys in Y]
                return all(b > a for a, b in zip(low, low[1:])) and low[-1] > 1e8
            e = [max(abs(y - L) for y in ys) for ys in Y]
        return all(mp.isfinite(y) for y in e) and all(b < a or b < mp.mpf('1e-20') for a, b in zip(e, e[1:])) and e[-1] < mp.mpf('1e-8') * max(1, abs(L))

    def tower(self):
        """Is there an e^(... e^x ...)?"""
        x, n = self.p.data['x'], {s: mp.mpf(1) for s in self.p.letters}
        inner = {r for q in self.p.data['f'].atoms(sp.exp) if q.exp.has(x) for r in q.exp.atoms(sp.exp) if r.exp.has(x)}
        for r in inner:
            a, up = self.p.data['a'], -1 if self.p.data['a'] == -sp.oo else 1
            for s in (1,) if a in (sp.oo, -sp.oo) else (1, -1):
                try:
                    with mp.workdps(30):
                        if mp.re(mp.mpmathify(build(r.exp)({**n, x: up * mp.mpf(40) if a in (sp.oo, -sp.oo) else at(a, n) + s / mp.mpf(40)}))) > 5:
                            return True
                except FAIL:
                    continue
        return False

    def steep(self, n, side, L):
        """For e^(e^x): 10^8 is too far out to calculate, and not needed, because such functions settle at once."""
        if self.p.data['f'].has(sp.sin, sp.cos, sp.tan):
            return False
        J = (4, 8, 16, 32, 64, 128)

        def values(dps):
            with mp.workdps(dps):
                g = self.walk(n, side)
                return [[mp.mpmathify(g(j * mp.sqrt(q))) for q in (1, 2, 3, 5)] for j in J]
        x, f = self.p.data['x'], self.p.data['f']            # 1 + e^(-e^x) is 1 even with 900 digits: then its powers say nothing
        a, up = self.p.data['a'], -1 if side == '-' or self.p.data['a'] == -sp.oo else 1
        sums = [[build(t) for t in (s, *s.args)] for s in f.atoms(sp.Add) if s.has(x)]
        held = [build(c) for q in sp.preorder_traversal(f) if isinstance(q, (sp.Pow, sp.Function, sp.Add)) for c in q.args if c.has(x) and c.args]
        with mp.workdps(1300):
            for j in J:
                k = j * mp.sqrt(5)
                t = {**n, x: up * k if a in (sp.oo, -sp.oo) else at(a, n) + up / k}
                for whole, *parts in sums:
                    P = [abs(q(t)) for q in parts]
                    if any(0 < q < mp.mpf('1e-800') * max(P) for q in P) or abs(whole(t)) < mp.mpf('1e-400') * max(P):
                        return False
                if any(abs(q(t) - 1) < mp.mpf('1e-800') for q in held):
                    return False
        try:
            with limit(5):
                A, B = values(900), values(1300)
        except TimeUp:
            return False
        flat = [z for ys in zip(A, B) for z in zip(*ys)]
        if not all(mp.isfinite(a) and abs(mp.im(a)) == 0 and (a == b or abs(a - b) <= mp.mpf('1e-20') * abs(b)) for a, b in flat):
            return False
        if not mp.isfinite(L):
            low = [min(mp.re(y) if L > 0 else -mp.re(y) for y in ys) for ys in B]
            return all(b > a for a, b in zip(low[2:], low[3:])) and low[-1] > 1e50
        e = [max(abs(y - L) for y in ys) for ys in B]
        return all(b < a or b < mp.mpf('1e-300') for a, b in zip(e[2:], e[3:])) and e[-1] < mp.mpf('1e-20') * max(1, abs(L))

    def slow(self, n, side, L):
        """For slow functions such as ln x and 1/ln x, much further out: x = 10^(10^m). Only beside 0 or at infinity, and only
        when settles() has not objected, because differences of large numbers are lost out there."""
        if self.p.data['a'] not in (0, sp.oo, -sp.oo) or self.p.data['f'].has(sp.sin, sp.cos, sp.tan, sp.cot) or self.settles(n, side, L) is not True:
            return False
        with mp.workdps(40):
            g = self.walk(n, side)
            far = [[mp.re(mp.mpmathify(g(mp.mpf(10)**(mp.mpf(10)**m * c)))) for c in (1, mp.sqrt(2), mp.sqrt(7))] for m in (2, 3, 4, 5, 6)]
        if not all(mp.isfinite(y) for ys in far for y in ys):
            return False
        if L in (mp.inf, -mp.inf):
            low = [min(y if L == mp.inf else -y for y in ys) for ys in far]
            return all(b > a for a, b in zip(low, low[1:])) and low[-1] > 1e5
        e = [max(abs(y - L) for y in ys) for ys in far]
        return all(b < a or b < mp.mpf('1e-20') for a, b in zip(e, e[1:])) and e[-1] < mp.mpf('1e-5') * max(1, abs(L))

    def compare(self, ans, v, exp=False):
        n = _num(v)
        r = at(ans, n) if not ans.has(sp.oo) else (mp.inf if ans == sp.oo else -mp.inf if ans == -sp.oo else None)
        if r is None:
            return None, None
        out = []
        for s in self.sides():
            g = self.walk(n, s)
            y = None
            if self.tower():                                     # the other tests look where e^(e^x) has too many digits
                if self.steep(n, s, r):
                    out.append(r)
                    continue
                self.trouble.append('the values do not settle near the point')
                return None, None
            try:
                if self.crawls(n, s, r):
                    out.append(r)
                    continue
                if self.settles(n, s, r) is False:
                    self.trouble.append('no limit was confirmed: along some paths to the point the values do not come close to the answer that was offered')
                    return mp.nan, r
            except FAIL:
                pass
            try:
                y = mp.limit(g, mp.inf, exp=exp)
            except FAIL:
                pass
            if y is not None and mp.isfinite(r) and mp.isfinite(y) and close(y, r, mp.mpf('1e-9')):
                out.append(r)
                continue
            ok = self.approaches(g, r)
            try:
                ok = ok or self.slow(n, s, r) or ok
            except FAIL:
                pass
            if ok:
                out.append(r)
            elif ok is False:
                return y if y is not None and mp.isfinite(y) else mp.nan, r
            else:
                self.trouble.append('the values do not settle near the point')
                return None, None
        return r, r

    def prepare(self, n=3):
        """Note it when the two one-sided limits clearly differ, so that the page can say why there is no answer."""
        if self.trouble or len(self.sides()) < 2:
            return []
        for v in self.points():
            n_ = _num(v)
            try:
                with limit(4), mp.workdps(DPS):
                    a, b = (mp.limit(self.walk(n_, s), mp.inf) for s in '+-')
                    sure = mp.isfinite(a) and mp.isfinite(b) and self.approaches(self.walk(n_, '+'), a) and self.approaches(self.walk(n_, '-'), b)
            except (TimeUp,) + FAIL:
                return []
            if sure and not close(a, b, mp.mpf('1e-6')):
                self.trouble.append('the limit does not exist: from the right it is %s, from the left %s' % (mp.nstr(a, 8), mp.nstr(b, 8)))
            return []
        return []

    def confirm(self, verdict, seconds=6):
        """The second check: points approaching the limit point exponentially (k = 10^2 ... 10^64)."""
        if self.tower():
            return verdict
        for v, y, r in verdict.samples[:1]:
            n = _num(v)
            try:
                with limit(seconds):
                    ok = all(self.approaches(self.walk(n, s), r) and self.settles(n, s, r) is not False for s in self.sides())
            except (TimeUp,) + FAIL:
                return verdict
            if ok:
                verdict.level, verdict.second = 'twice', 'points approaching the limit ever closer'
        return verdict


class Taylor(Base):
    differ = 'the coefficients differ from numerical Taylor coefficients'

    def compare(self, ans, v, method='step'):
        d = self.p.data
        n, x = _num(v), d['x']
        a = at(d['a'], n)
        F = build(d['f'])
        g = lambda t: F({**n, x: t})
        y = mp.taylor(g, a, d['n']) if method == 'step' else mp.taylor(g, a, d['n'], method='quad', radius=mp.mpf('0.05'))
        P = sp.expand(ans.subs(d['x'], d['x'] + d['a']))
        r = [at(P.coeff(d['x'], k) if k else P.subs(d['x'], 0), n) for k in range(d['n'] + 1)]
        if any(not mp.isfinite(c) for c in y):
            return None, None
        return [mp.re(c) if abs(mp.im(c)) < 1e-20 else c for c in y], r

    def check(self, ans, quick=False):
        P = ans.value.removeO() if hasattr(ans.value, 'removeO') else ans.value
        x = self.p.data['x']
        if not sp.expand(P.subs(x, x + self.p.data['a'])).is_polynomial(x) or sp.degree(sp.expand(P), x) > self.p.data['n']:
            return Verdict('no', 'the answer is not a polynomial of the right degree')
        ans = type(ans)(P, ans.engine, ans.conditions, ans.entry, ans.steps)
        return super().check(ans, quick)

    def confirm(self, verdict, seconds=6):
        for v, _, r in verdict.samples[:2]:
            try:
                with limit(seconds), mp.workdps(DPS):
                    y, _ = self.compare(self.answer, v, 'quad')
            except (TimeUp,) + FAIL:
                continue
            if y is None:
                continue
            if close(y, r, mp.mpf('1e-8')):
                verdict.level, verdict.second = 'twice', 'Taylor coefficients computed along a small circle'
            else:
                verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
            return verdict
        return verdict


def uncancelled(v):
    from ..present import uncancelled as u
    return u(v)


class Same(Base):
    """simplify, factor, expand: the answer must have the same value as the expression."""
    differ = 'the answer does not have the same value as the expression'
    NEEDED = 4

    def compare(self, ans, v):
        n = _num(v)
        y = at(self.p.data['e'], n)
        return (y, at(ans, n)) if mp.isfinite(y) else (None, None)

    def check(self, ans, quick=False):
        if self.p.type == 'factor' and not (ans.value.is_Mul or ans.value.is_Pow or ans.value.is_Atom or ans.value.is_Function):
            return Verdict('no', 'the answer is not a product')
        if self.p.type == 'simplify' and ans.value != self.p.data['e'] and size(ans.value) >= size(self.p.data['e']) and \
                not (uncancelled(self.p.data['e']) and not uncancelled(ans.value)):      # cancelling a common factor is simpler
            return Verdict('no', 'the answer is not simpler than the expression')
        if self.p.type == 'expand' and sp.expand(ans.value) != ans.value:
            return Verdict('no', 'the answer is not fully expanded')
        return super().check(ans, quick)

    def confirm(self, verdict, seconds=6):
        try:
            with limit(seconds):
                if sp.simplify(sp.expand(self.p.data['e'] - self.answer)) == 0:
                    verdict.level, verdict.second = 'twice', 'SymPy showing the difference is zero'
        except (TimeUp, Exception):
            pass
        return verdict


SECOND = {'sure': 'interval arithmetic, which rules out every other real solution between −50 and 50',
          'part': 'interval arithmetic, which rules out every other real solution in the range the answer names',
          'crowd': 'interval arithmetic, which rules out every other real solution between −50 and 50 wherever the solutions do not crowd together',
          'search': 'a search for real solutions, close between −50 and 50 and coarser beyond, which found no others',
          'all': 'finding every solution of the system numerically, complex ones included, so none is missing',
          'linear': 'the determinant of the linear system: it is not zero, so there is exactly one solution'}


class Solve(Base):
    """Every solution must satisfy every equation; for one polynomial equation, no root may be missing."""
    differ = 'a solution does not satisfy the equations'

    def solutions(self, ans):
        S = list(ans.args) if isinstance(ans, sp.FiniteSet) else [ans]
        xs = self.p.data['xs']
        out = []
        for s in S:
            vals = list(s.args) if isinstance(s, sp.Tuple) else [s]
            if len(vals) != len(xs):
                raise ValueError('wrong number of values')
            out.append(dict(zip(xs, vals)))
        return out

    def _check(self, ans, quick=False):
        self.answer, self.complete, self.engine = ans.value, '', ans.engine
        part = next((re.search(r'(\d+) are listed', str(s)) for s in ans.steps if str(s).startswith('Only the solutions between')), None)
        self.reach = int(part[1]) if part else None                     # the answer says itself that it stops there
        part = next((re.search(r'> 1/(\d+) are listed', str(s)) for s in ans.steps if str(s).startswith('Only the solutions with')), None)
        self.inner = 1 / mp.mpf(int(part[1])) if part else 0            # and here, that it stops before 0
        good = []
        try:
            sols = self.solutions(ans.value)
        except ValueError as z:
            return Verdict('no', str(z))
        if not sols:
            return Verdict('no', 'no solutions were given')
        from ..roots import counter
        known = set(self.p.letters) | set(self.p.data['xs'])
        whole = sorted({c for s in sols for e in s.values() for c in [counter(e, known)] if c is not None}, key=str)
        if len({c.name for c in whole}) > 1:
            return Verdict('no', 'more than one whole number is free')
        from ..inside import fits
        of = lambda s: next((c for c in whole if any(c in e.free_symbols for e in s.values())), None)
        sols = [(s, k) for s in sols for k in ([k for k in (-3, -1, 0, 1, 2, 5, 11) if fits(of(s), k)] if of(s) is not None else (0,))]
        for v in self.points(ans.conditions):
            worst = mp.mpf(0)
            try:
                with mp.workdps(DPS), limit(6):
                    for s, k in sols:
                        n = {**_num(v), **{c: mp.mpf(k) for c in whole}}
                        point = {**n, **{x: at(e, n) for x, e in s.items()}}
                        if any(abs(at(g, point)) < mp.mpf('1e-20') for g in self.p.data.get('gone', ())):
                            return Verdict('wrong', 'the equation has no value at one of the solutions', good)
                        for e in self.p.data['eqs']:
                            size = sum(abs(at(t, point)) for t in sp.Add.make_args(sp.expand(e)))
                            if size < mp.mpf('1e-12') * (1 + max(abs(point[x]) for x in s)):      # cos x = 0 has one term: compare with a point close by
                                try:
                                    size += abs(at(e, {**point, **{x: point[x] * mp.mpf('1.001') + mp.mpf('0.001') for x in s}}))
                                except FAIL:
                                    pass
                            size = size or 1
                            worst = max(worst, abs(at(e, point)) / size)
            except (TimeUp,) + FAIL:
                continue
            if worst > mp.mpf('1e-12'):
                return Verdict('wrong', self.differ, good + [(v, 0, worst)])
            good.append((v, 0, worst))
            if len(good) >= (1 if quick else 3) or not self.p.letters:
                break
        if not good:
            return Verdict('no', 'the solutions could not be put back into the equations', good)
        return Verdict('yes', '', good)

    def count(self, v, seconds=6):
        """One polynomial equation in one unknown: (different roots of the polynomial, solutions given); None otherwise."""
        eqs, xs = self.p.data['eqs'], self.p.data['xs']
        if len(eqs) != 1 or len(xs) != 1:
            return None
        x = xs[0]
        try:
            q = sp.Poly(sp.numer(sp.together(eqs[0])), x)
        except sp.PolynomialError:
            return None
        if q.degree() < 1 or q.degree() > 30:
            return None
        n = _num(v)
        try:
            with limit(seconds), mp.workdps(DPS):
                roots = mp.polyroots([at(c, n) for c in q.all_coeffs()], maxsteps=200, extraprec=60)
                distinct = []
                for z in roots:
                    if all(abs(z - w) > 1e-8 * max(1, abs(z)) for w in distinct):
                        distinct.append(z)
                den = sp.denom(sp.together(eqs[0]))
                distinct = [z for z in distinct if abs(at(den, {**n, x: z})) > 1e-15 and all(abs(at(g, {**n, x: z})) > 1e-12 for g in self.p.data.get('gone', ()))]
                found = [at(s[x], n) for s in self.solutions(self.answer)]
        except (TimeUp,) + FAIL + (mp.mp.NoConvergence,):
            return None
        return distinct, found

    def check(self, ans, quick=False):
        v = self._check(ans, quick)
        if v.level == 'yes':
            c = self.count(v.samples[0][0])
            if c and not all(any(abs(z - w) < 1e-8 * max(1, abs(z)) for w in c[1]) for z in c[0]):
                missing = sum(not any(abs(z - w) < 1e-8 * max(1, abs(z)) for w in c[1]) for z in c[0])
                return Verdict('no', 'every solution shown is correct, but %d of the %d solutions %s missing' % (
                    missing, len(c[0]), 'is' if missing == 1 else 'are'), v.samples)
            if c is None:
                self.complete, lost = self.search([q[0] for q in v.samples])
                if lost is not None:
                    return Verdict('no', 'every solution shown is correct, but a real solution is missing: %s' % lost, v.samples)
                if not self.complete:
                    v.note = 'This check does not show whether there are more solutions.'
                elif self.complete == 'none':
                    v.note = 'A search found no real solution between −50 and 50. There may be more complex ones.'
        return v

    complete = ''

    def search(self, samples):
        """(how the list was found to be complete or '', a solution that is missing or None)."""
        from ..fns import to_sympy
        from ..roots import Line, missing, scan
        from ..rootsystem import every
        xs, eqs = self.p.data['xs'], [to_sympy(e) for e in self.p.data['eqs']]
        sols = self.solutions(self.answer)
        if len(xs) > 1 or len(eqs) > 1:
            return every(eqs, xs, sols, _num(samples[0]), DPS)
        x, known = xs[0], set(self.p.letters) | set(xs)
        if not self.p.letters:
            try:
                L = [Line(s[x], {}, known) for s in sols]
            except FAIL:
                L = []
            if any(l.curved for l in L):
                from ..isolate import crowded
                from ..second import NotCovered
                try:
                    kind, r, _ = crowded(eqs[0], x, {}, L)
                except (NotCovered, TypeError, ValueError, AttributeError):
                    return '', None
                return ('', '%s ≈ %s' % (x, mp.nstr(r, 7))) if kind == 'lost' else ('crowd' if kind == 'all' else '', None)
        sure, real = not eqs[0].has(sp.gamma, sp.loggamma, sp.polygamma, sp.factorial), False      # poles without end: solutions without end
        for v in samples[:2]:
            n = _num(v)
            key = tuple(sorted((str(s), str(z)) for s, z in v.items()))
            if key not in self.scans:
                self.scans[key] = scan(eqs[0], x, n)
            R = self.scans[key]
            if R is None:
                sure = False
                continue
            R = [(r, touch) for r, touch in R if (not self.reach or abs(r) < self.reach) and abs(r) > self.inner and all(abs(at(g, {**n, x: r})) > 1e-9 for g in self.p.data.get('gone', ()))]
            try:
                lost = missing(R, [s[x] for s in sols], n, known)
                real = real or any(abs(mp.im(Line(s[x], n, known).a)) < mp.mpf('1e-15') for s in sols)
            except FAIL:
                sure = False
                continue
            if lost:
                at_ = ', '.join('%s = %s' % (k, z) for k, z in v.items())
                return '', '%s ≈ %s%s' % (x, mp.nstr(lost[0], 7), ' when ' + at_ if at_ else '')
        if samples:
            kind, r = self.isolated(eqs[0], x, _num(samples[0]), sols, known)
            if kind == 'lost':
                return '', '%s ≈ %s' % (x, mp.nstr(r, 7))
            if kind == 'all' and real:
                return 'part' if self.reach or self.inner else 'sure', None
            if getattr(self, 'engine', '') == 'roots':           # found by the search, so the search cannot be its second check
                return '', None
        return ('' if not sure else 'search' if real else 'none'), None

    def isolated(self, f, x, n, sols, known):
        from ..isolate import compare
        from ..roots import Line
        try:
            L = [Line(s[x], n, known) for s in sols]
            gone = [build(to_sympy(g)) for g in self.p.data.get('gone', ())]
        except FAIL:
            return '', None

        def here(r, tol):
            return any(l.near(r, tol) for l in L) or any(
                abs(g({**n, x: r})) < tol * 10 for g in gone)
        R = []
        for l in L:
            R += l.members(-51, 51, 41)
        return compare(f, x, n, here, sorted((r for r in R if abs(r) <= 51), key=abs), reach=self.reach or 50, safe=[(-float(self.inner), float(self.inner))] if self.inner else [])

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.scans = {}

    def prepare(self, n=3):
        """When one equation has no real solution in reach, say so if nothing else is found."""
        from ..fns import to_sympy
        from ..roots import scan
        d = self.p.data
        if len(d['eqs']) == 1 and len(d['xs']) == 1 and not self.p.letters and not d['eqs'][0].is_polynomial(d['xs'][0]):
            self.scans[()] = scan(to_sympy(d['eqs'][0]), d['xs'][0])
            if self.scans[()] == []:
                self.trouble.append('a search found no real solution between −50 and 50')
        if len(d['eqs']) == 1 and len(d['xs']) == 1:
            f, x = to_sympy(d['eqs'][0]), d['xs'][0]
            if sp.simplify(f) == 0:
                self.trouble.append('both sides are always equal, so every value of %s is a solution%s' % (x, ' where the equation has a value' if d.get('gone') else ''))
            elif d.get('gone') and f.is_polynomial(x):
                S = list(sp.roots(f, x)) if f.has(x) else []
                if S and all(any(sp.simplify(g.subs(x, s)) == 0 for g in d['gone']) for s in S):
                    self.trouble.append('no solution: the equation has no value at %s, the only place where it could hold' % ', '.join('%s = %s' % (x, s) for s in S))
        if len(d['xs']) > 1 and not self.p.letters and all(e.is_polynomial(*d['xs']) and sp.Poly(e, *d['xs']).total_degree() == 1 for e in d['eqs']):
            J = sp.Matrix([[sp.diff(e, x) for x in d['xs']] for e in d['eqs']])
            b = sp.Matrix([-e.subs({x: 0 for x in d['xs']}) for e in d['eqs']])
            if J.row_join(b).rank() > J.rank():
                self.trouble.append('the equations contradict each other, so there is no solution')
            elif J.rank() < len(d['xs']):
                self.trouble.append('the equations do not fix every unknown: there are infinitely many solutions')
        return []

    def confirm(self, verdict, seconds=6):
        if self.complete in SECOND:
            verdict.level, verdict.second = 'twice', SECOND[self.complete]
            return verdict
        c = self.count(verdict.samples[0][0], seconds)
        if c and len(c[0]) == len(c[1]):
            verdict.level, verdict.second = 'twice', "a count of the polynomial's roots, so none is missing"
        return verdict


for name, C in (('derivative', Derivative), ('limit', Limit), ('taylor', Taylor), ('simplify', Same), ('factor', Same),
                ('expand', Same), ('solve', Solve)):
    register(ProblemType(name, read if name == 'derivative' else (lambda t: None), show, C, list(ENGINES) + (['roots'] if name == 'solve' else [])))

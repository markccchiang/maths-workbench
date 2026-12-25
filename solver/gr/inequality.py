"""Inequalities in one unknown, by signs: find every point where the truth of the inequality can change (the two sides are equal, or
one of them has no value), then try one value between each two neighbours, and the points themselves.

A solution is a SymPy set of intervals. When the functions repeat, as in sin x > 1/2, it is Tuple(set, T): the same set again
after each whole multiple of T.
"""
import itertools
import random

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from .numeric import build, cond
from .problem import Answer, Problem
from .roots import FAIL, Line, counter, missing, new_counter, polynomial, scan

OPS = {'<': lambda s: s < 0, '>': lambda s: s > 0, '<=': lambda s: s <= 0, '>=': lambda s: s >= 0,
       'real': lambda s: True}                               # f has a real value: for the domain of f (gr/types/domain.py)
TEX = {'<': '<', '>': '>', '<=': r'\le', '>=': r'\ge', 'real': r'\in\mathbb{R}'}


class NotThisKind(Exception):
    pass


def equation(f, x, letters=()):
    return Problem('solve', '', dict(eqs=[f], xs=[x]), list(letters))


def zeros(g, x, letters=(), env=None):
    """Every real solution of g = 0, as formulas where there are any."""
    from .roots import solve
    g = sp.expand(g) if g.is_polynomial(x) else g
    if not g.has(x):
        return []                                                # the same for every x
    if all(isinstance(q, sp.exp) or not q.has(x) for q in sp.Mul.make_args(sp.factor(g))):
        return []                                                # never zero
    if letters and g.has(sp.Abs):                                # with either sign inside each | |, then keep those that fit
        A, S = [q for q in g.atoms(sp.Abs) if q.has(x)], []
        if env is None or len(A) > 3 or any(q.args[0].has(sp.Abs) for q in A):
            raise NotThisKind('letters')
        for signs in itertools.product((1, -1), repeat=len(A)):
            S += [z for z in zeros(g.subs({q: s * q.args[0] for q, s in zip(A, signs)}), x, letters, env) if z not in S]
        with mp.workdps(40):
            return [z for z in S if abs(build(g)({**env, x: number(z, env)})) < mp.mpf('1e-25')]
    if letters:
        if not g.is_polynomial(x) and not sp.solve(sp.numer(sp.together(g)), x):
            raise NotThisKind('letters')
        S = sp.solve(g, x)
        if env is None:
            return [z for z in S if z.is_real is not False]
        with mp.workdps(40):                                     # real for these values of the letters?
            return [z for z in S if abs(mp.im(mp.mpmathify(build(z)(env)))) < mp.mpf('1e-30')]
    if g.is_polynomial(x):
        return [z for z in polynomial(g, x)[0].args if abs(sp.im(sp.N(z, 30))) < 1e-20]
    got = solve(equation(g, x))
    S = list(got[0][0].args) if got else []
    if not S:                                                    # log(x/10)/log(10) = 1: SymPy's own solve, when it is quick
        try:
            with limit(5):
                S = [z for z in sp.solve(g, x) if z.is_real is not False and sp.simplify(g.subs(x, z)) == 0]
        except (TimeUp, NotImplementedError, ValueError, TypeError):
            S = []
    if any(counter(z, {x}) for z in S):
        return S
    R = scan(g, x)
    if R is None and not S:
        raise NotThisKind('the points where the sides are equal could not be listed')
    if R and missing(R, S, {}, {x}):
        raise NotThisKind('points are missing')
    return [z for z in S if abs(sp.im(sp.N(z, 30))) < 1e-20]


def edges(f, x, letters=(), env=None):
    """[(point, has f no value there?)]: poles, and the edges of the range where f is real."""
    out = []
    for t in sp.preorder_traversal(f):
        if not t.has(x) or t == x or t.is_Add or t.is_Mul:
            continue
        g, none = [], True
        if isinstance(t, sp.exp) or isinstance(t, sp.Abs):
            continue
        if t.is_Pow:
            b, e = t.as_base_exp()
            if not b.has(x):
                continue
            if e.is_Integer and e > 0:
                continue
            g, none = [b], bool(e.is_negative) or e.has(x)
        elif isinstance(t, sp.log):
            g = [t.args[0]]
        elif isinstance(t, (sp.tan, sp.sec)):
            g = [sp.cos(t.args[0])]
        elif isinstance(t, (sp.cot, sp.csc)):
            g = [sp.sin(t.args[0])]
        elif isinstance(t, (sp.sin, sp.cos, sp.sinh, sp.cosh, sp.tanh, sp.atan, sp.asinh, sp.erf)):
            continue
        elif isinstance(t, (sp.asin, sp.acos)):
            g, none = [t.args[0] - 1, t.args[0] + 1], False
        elif isinstance(t, sp.acosh):
            g, none = [t.args[0] - 1], False
        elif isinstance(t, sp.atanh):
            g = [t.args[0] - 1, t.args[0] + 1]
        else:
            raise NotThisKind('the function %s' % type(t).__name__)
        for q in g:
            out += [(z, none) for z in zeros(q, x, letters, env)]
    return out


class Truth:
    """Do all the relations hold at a number t?"""

    def __init__(self, rels, x, env=None, gone=()):
        self.x, self.env = x, dict(env or {})
        self.gone = [build(to_sympy(g)) for g in gone]             # divisors that cancelled while the problem was read
        self.base = [build(b) for f, _ in rels for b in {q.base for q in f.atoms(sp.Pow) if q.exp.has(x) and q.base.has(x)}]
        self.F = [(build(f), [build(t) for t in sp.Add.make_args(sp.expand(f) if f.is_polynomial(x) else f)], OPS[op]) for f, op in rels]
        self.loose = [op == 'real' for _, op in rels]             # at the end of where sqrt(x^2 - 2) is real, rounding leaves x^2 - 2 a tiny negative number
        self.parts = [[build(q) for q in sp.preorder_traversal(f) if q.free_symbols and q != f and not q.is_Symbol and not q.is_Add and not q.is_Mul]
                      if op == 'real' else [] for f, op in rels]   # for the domain every part needs a value: 1/log(x) at 0 is not 1/(-oo) = 0

    def sign(self, i, t, tol='1e-22'):
        """-1, 0, 1, or None where the sides are not both real."""
        F, T, _ = self.F[i]
        with mp.workdps(40):
            try:
                if any(abs(b({**self.env, self.x: t})) < mp.mpf('1e-25') for b in self.gone) or any(mp.re(b({**self.env, self.x: t})) <= 0 for b in self.base):          # x^x is taken for x > 0 only
                    return None
                v = mp.mpmathify(F({**self.env, self.x: t}))
                if not mp.isfinite(v):
                    return None
                for q in self.parts[i]:
                    w = mp.mpmathify(q({**self.env, self.x: t}))
                    if not mp.isfinite(w) or abs(mp.im(w)) > mp.mpf('1e-15') * (1 + abs(w)):
                        return None
                size = sum(abs(q({**self.env, self.x: t})) for q in T)
            except FAIL:
                return None
            if abs(mp.im(v)) > mp.mpf('1e-15' if self.loose[i] else '1e-30') * (1 + size):
                return None
            if abs(v) <= mp.mpf(tol) * (size or 1):
                return 0
            beside = []
            for h in (mp.mpf('1e-4'), -mp.mpf('1e-4')):         # cos x at pi/2: nothing to compare with but the values on both sides
                try:
                    beside.append(abs(F({**self.env, self.x: t + h * (1 + abs(t))})))
                except FAIL:
                    continue
            if beside and abs(v) < mp.mpf('1e-18') and abs(v) < mp.mpf('1e-16') * min(beside):
                return 0
            return int(mp.sign(mp.re(v)))

    def __call__(self, t, tol='1e-22'):
        for i, (_, _, ok) in enumerate(self.F):
            s = self.sign(i, t, tol)
            if s is None or not ok(s):
                return False
        return True


def number(e, env=None):
    with mp.workdps(40):
        return mp.re(mp.mpmathify(build(sp.sympify(e))(env or {})))


def solve(rels, x, letters=(), env=None, cut=()):
    try:
        return _solve(rels, x, letters, env, cut)
    except NotThisKind:
        if letters:
            raise
        r = split(rels, x, cut)
        if r is None:
            raise
        return r


def split(rels, x, cut=()):
    """x sin x > 0: the factor x changes sign only at 0, so for x > 0 and for x < 0 an inequality is left that repeats.
    value: Tuple((where, set), ...), or None when the relations are not such products."""
    from .trig import TRIG
    parted, places = [], {}
    for f, op in [(to_sympy(f), op) for f, op in rels]:
        F = [q for q in sp.Mul.make_args(sp.factor(sp.together(f)))]
        g = sp.Mul(*[q for q in F if not q.has(*TRIG)])
        h = sp.Mul(*[q for q in F if q.has(*TRIG)])
        if g.has(x):
            for z, gone in [(z, False) for z in zeros(g, x)] + edges(g, x):
                places[z] = places.get(z, False) or gone
        parted.append((g, h, op))
    for c in cut:
        for z in zeros(to_sympy(c), x):
            places[z] = True
    if not places or not any(h.has(*TRIG) for _, h, _ in parted) or any(new_or(z, x) for z in places):
        return None
    P = sorted(places, key=number)
    holds = Truth([(to_sympy(f), op) for f, op in rels], x, None, cut)
    ends = [-sp.oo] + P + [sp.oo]
    pieces, rows, middle = [], [], []
    for lo, hi in zip(ends, ends[1:]):
        t = _easy(number(lo) if lo != -sp.oo else number(hi) - 60, number(hi) if hi != sp.oo else number(lo) + 60, lo, hi)
        signs, sub = [], []
        for g, h, op in parted:
            s = sp.sign(sp.re(sp.N(g.subs(x, t), 25)))
            if not sp.N(g.subs(x, t), 25).is_real or s == 0:
                signs = None
                break
            signs.append(int(s))
            sub.append((int(s) * h, op))
        if signs is None:                                        # not real there
            rows.append((lo, hi, None, sp.EmptySet))
            continue
        v = _solve(sub, x)['value']
        rows.append((lo, hi, signs, v))
        where = sp.Interval(lo, hi, not (lo != -sp.oo and holds(number(lo))), not (hi != sp.oo and holds(number(hi))))
        if v in (sp.EmptySet, sp.S.EmptySet):
            continue
        if sp.oo in (hi, -lo):
            pieces.append(sp.Tuple(where, v))
        else:
            middle += within(v, where)
    for z in P:                                                  # the places themselves
        if holds(number(z)) and not any(Member(v)(number(z)) and z in w for w, v in pieces) and not any(z in s for s in middle):
            middle.append(sp.FiniteSet(z))
    if middle:
        pieces.append(sp.Tuple(sp.Interval(-sp.oo, sp.oo), middle[0] if len(middle) == 1 else sp.Union(*middle, evaluate=False)))
    if not pieces:
        v = sp.EmptySet
    elif len(pieces) == 2 and not middle and pieces[0][1] == pieces[1][1] and len(P) == 1 and Member(pieces[0][1])(number(P[0])) == holds(number(P[0])):      # the same on both sides
        v = pieces[0][1]
    elif len(pieces) == 1 and pieces[0][0] == sp.Interval(-sp.oo, sp.oo):
        v = pieces[0][1]
    else:
        v = sp.Tuple(*sorted(pieces, key=lambda q: -sp.oo if q[0].start == -sp.oo else number(q[0].start)))
    return dict(value=v, points=[(z, places[z]) for z in P], rows=rows, period=None, split=parted)


def new_or(z, x):
    return counter(z, {x}) is not None


def within(v, where):
    """The part of a repeating set between two numbers, as a list of intervals."""
    I, T = parts(v)
    out, a, b = [], number(where.start), number(where.end)
    for lo, hi, p, q in I:
        K = [0] if T is None else range(int(mp.floor((a - number(hi)) / number(T))), int(mp.ceil((b - number(lo)) / number(T))) + 1)
        if len(K) > 60:
            raise NotThisKind('there are too many intervals')
        for k in K:
            s = sp.Interval(lo, hi, not p, not q) if lo != hi else sp.FiniteSet(lo)
            if T is not None and k:
                s = sp.Interval(sp.simplify(lo + k * T), sp.simplify(hi + k * T), not p, not q) if lo != hi else sp.FiniteSet(sp.simplify(lo + k * T))
            c = s.intersect(where)
            if c != sp.EmptySet:
                out.append(c)
    return sorted(out, key=lambda s: number(s.inf))


def _solve(rels, x, letters=(), env=None, cut=()):
    """dict(value, points, rows): rows are [(lo, hi, a value between them, true there?)]. env: values of the letters, to order the points."""
    rels = [(to_sympy(f), op) for f, op in rels]
    equal = [zeros(f, x, letters, env) if op != 'real' else [] for f, op in rels]     # where f is real, its zeros do not count
    none = [q for f, _ in rels for q in edges(f, x, letters, env)] + [q for g in cut for q in edges(1 / to_sympy(g), x, letters, env)]
    points = {}
    for z, gone in [(z, False) for Z in equal for z in Z] + none:
        points[z] = points.get(z, False) or gone
    n = next((c for z in points for c in [counter(z, set(letters) | {x})] if c is not None), None)
    T = None
    if n is not None:
        steps = [sp.Abs(sp.diff(z, c)) for z in points for c in [counter(z, {x})] if c is not None]
        if len(steps) != len(points) or not all((s / steps[0]).is_Rational for s in steps):
            raise NotThisKind('the pattern does not repeat')
        T = sp.ilcm(*[(s / steps[0]).p for s in steps]) * steps[0] / sp.igcd(*[(s / steps[0]).q for s in steps]) if len(set(steps)) > 1 else steps[0]
        for k in range(1, 5):                                   # the functions must repeat as well
            if all(_same(f, f.subs(x, x + k * T), x) for f, _ in rels):
                T = k * T
                break
        else:
            raise NotThisKind('the function does not repeat')
        one = {}
        for z, gone in points.items():
            c = counter(z, {x})
            a, b = z.subs(c, 0), sp.Abs(sp.diff(z, c))
            for j in range(int(T / b)):
                r = sp.simplify(a + j * b)
                r = sp.simplify(r - T * sp.floor(r / T)) if not r.has(sp.Float) else r
                same = next((q for q in one if abs(number(q - r)) < 1e-18), r)
                one[same] = one.get(same, False) or gone
        points = one
    holds = Truth(rels, x, env, cut)
    P = []
    for z in sorted(points, key=lambda z: number(z, env)):      # the same point from two sources
        if P and abs(number(z, env) - number(P[-1][0], env)) < 1e-18 * (1 + abs(number(z, env))):
            P[-1] = (min(P[-1][0], z, key=sp.count_ops), P[-1][1] or points[z])
        else:
            P.append((z, points[z]))
    N = [number(z, env) for z, _ in P]
    if not P:
        t = sp.Integer(0) if not _undefined(rels, x, 0) else sp.Integer(1)
        ok = _steady(holds, mp.mpf(-40), mp.mpf(40))
        return dict(value=sp.Interval(-sp.oo, sp.oo) if ok else sp.EmptySet, points=[], rows=[(-sp.oo, sp.oo, t, ok)], period=None)
    rows = []
    if T is None:
        gaps = [(-sp.oo, P[0][0], N[0] - 60, N[0])] + [(P[i][0], P[i + 1][0], N[i], N[i + 1]) for i in range(len(P) - 1)] + [(P[-1][0], sp.oo, N[-1], N[-1] + 60)]
    else:
        gaps = [(P[i][0], P[i + 1][0], N[i], N[i + 1]) for i in range(len(P) - 1)] + [(P[-1][0], P[0][0] + T, N[-1], N[0] + number(T))]
    for lo, hi, a, b in gaps:
        rows.append((lo, hi, _easy(a, b, lo, hi), _steady(holds, a, b)))
    at = [not gone and (holds(t, '1e-18' if z.has(sp.Float) else '1e-22')) for (z, gone), t in zip(P, N)]
    S = []                                                       # [lo, hi, lo in, hi in], from left to right

    def put(lo, hi, a, b):
        if S and S[-1][1] == lo and (S[-1][3] or a):
            S[-1][1], S[-1][3] = hi, b
        else:
            S.append([lo, hi, a, b])
    k = len(P)
    if T is None:
        for i, (lo, hi, _, ok) in enumerate(rows):
            if i and at[i - 1] and not rows[i - 1][3] and not ok:
                S.append([lo, lo, True, True])
            if ok:
                put(lo, hi, i > 0 and at[i - 1], i < k and at[i])
    else:
        if all(r[3] for r in rows) and all(at):
            return dict(value=sp.Interval(-sp.oo, sp.oo), points=P, rows=rows, period=None)
        first = next((i for i in range(k) if not (rows[i - 1][3] and at[i])), 0)          # start where a run begins
        for j in range(k):
            i = (first + j) % k
            lift = T if first + j >= k else 0
            lo, hi, _, ok = rows[i]
            if at[i] and not rows[i - 1][3] and not ok:
                S.append([lo + lift, lo + lift, True, True])
            if ok:
                put(lo + lift, hi + lift, at[i], at[(i + 1) % k])
    if T is not None:                                            # the copy nearest to 0: -pi/3 < x < pi/3
        for s in S:
            k = sp.floor(sp.nsimplify(sp.Rational(str(mp.nstr(number((s[0] + s[1]) / 2) / number(T), 20))), rational=True).limit_denominator(10**9) + sp.Rational(1, 2))
            if k and number((s[0] + s[1]) / 2 - k * T) < -number(T) / 2 + mp.mpf('1e-9'):
                k -= 1
            s[0], s[1] = sp.simplify(s[0] - k * T), sp.simplify(s[1] - k * T)
        S.sort(key=lambda s: number(s[0]))
    sets = [sp.FiniteSet(lo) if lo == hi else sp.Interval(lo, hi, not a, not b) for lo, hi, a, b in S]
    v = sp.EmptySet if not sets else sets[0] if len(sets) == 1 else sp.Union(*sets, evaluate=False)
    return dict(value=sp.Tuple(v, T) if T is not None and sets else v, points=P, rows=rows, period=T)


def sampled(p, n, rng, more=()):
    """Values of the letters that meet the conditions, with the edge itself where a condition is <= or >=."""
    from .scope import num, tests_of, wide
    conds = [c for c in p.conditions + p.assumed + list(more) if isinstance(c, sp.core.relational.Relational)]
    tests = tests_of(conds)
    out = wide(p.letters, tests, rng, n)
    for c in conds:
        if isinstance(c, (sp.LessThan, sp.GreaterThan)) and not c.has(sp.oo, -sp.oo):
            hit = 0
            for v in wide(p.letters, [], rng, 12):
                for s in sorted(c.free_symbols, key=str):
                    for z in sp.solve((c.lhs - c.rhs).subs({k: w for k, w in v.items() if k != s}), sp.Dummy() if s not in c.free_symbols else s):
                        w = {**v, s: z}
                        if z.is_Rational and all(t(num(w)) for t in tests) and hit < 2 and w not in out:
                            out.append(w)
                            hit += 1
    return [num(v) for v in out]


def natural(p):
    """Conditions the problem itself suggests: signs of leading coefficients and discriminants, the order of the points."""
    x, G = p.data['x'], []
    for f, _ in p.data['rels']:
        for q, _ in sp.factor_list(sp.numer(sp.together(f)))[1] if not f.atoms(sp.Function, sp.Abs) else []:
            if q.has(x) and q.is_polynomial(x):
                P = sp.Poly(q, x)
                G += [P.LC()] + ([sp.factor(P.discriminant())] if P.degree() == 2 else [])
    out = []
    for g in G:
        if g.free_symbols and g.free_symbols <= set(p.letters):
            plus, minus = [t for t in sp.Add.make_args(sp.expand(g)) if not t.could_extract_minus_sign()], [t for t in sp.Add.make_args(sp.expand(g)) if t.could_extract_minus_sign()]
            l, r = sp.Add(*plus), -sp.Add(*minus)
            out += [c for c in (sp.Gt(l, r), sp.Lt(l, r)) if c not in (sp.true, sp.false)]
    return list(dict.fromkeys(out))


def cases(p, n=40):
    """[(answer, conditions)] when there are letters: the answer at many values of them, and what separates the cases."""
    from .scope import candidates
    d = p.data
    if 'cases' in d:
        return d['cases']
    seen = []
    for env in sampled(p, n, random.Random(5)):
        try:
            seen.append((env, solve(d['rels'], d['x'], p.letters, env, d['gone'])['value']))
        except NotThisKind:
            continue
    d['seen'] = seen
    values = sorted({v for _, v in seen}, key=lambda v: -sum(v == w for _, w in seen))
    if len(values) < 2:
        d['cases'] = [(v, []) for v in values]
        return d['cases']
    own = natural(p)
    C = [[c] for c in candidates(p.letters) + own]
    few = own + [f(s, 0) for s in p.letters if not s.is_positive for f in (sp.Gt, sp.Lt)]
    C += [[a, b] for i, a in enumerate(few) for b in few[i + 1:]]
    truth = {}

    def holds(c, k):
        if (c, k) not in truth:
            truth[c, k] = bool(cond(c)(seen[k][0]))
        return truth[c, k]
    out = []
    for v in values[:6]:
        for c in C:
            if all(all(holds(q, k) for q in c) == (w == v) for k, (_, w) in enumerate(seen)):
                out.append((v, c))
                break
    d['cases'] = out
    return out


def others(p, a, found=None):
    """The other cases for the page: [dict(when, text)]."""
    from .reader import split_conditions
    from .scope import _possible, strictly
    body, words = split_conditions(p.text)
    add = lambda t: '%s for %s%s' % (body, words + ', ' if words else '', t.replace('**', '^'))
    tex = lambda c: sp.latex(c, ln_notation=True)
    out = []
    for v, C in cases(p) if found is None else found:
        if v != a.value and C:
            out.append(dict(when=',\\ '.join(map(tex, C)), text=add(', '.join(str(c) for c in C))))
    tests = [strictly(c) for c in p.conditions + p.assumed]
    for c in a.conditions:                                       # the edge between two cases
        for s in sorted(c.free_symbols, key=str):
            z = next((z for z in sp.solve(c.lhs - c.rhs, s) if _possible(s, z, set(p.letters), tests)), None)
            if z is not None:
                out.append(dict(when='%s = %s' % (tex(s), tex(z)), text=add('%s=%s' % (s, z))))
                break
    return out


def _same(f, g, x):
    F, G = build(f), build(g)
    with mp.workdps(30):
        for t in ('0.371', '1.237', '2.919', '-0.783'):
            try:
                a, b = F({x: mp.mpf(t)}), G({x: mp.mpf(t)})
            except FAIL:
                return False
            if abs(a - b) > 1e-20 * (1 + abs(a)):
                return False
    return True


def _undefined(rels, x, t):
    T = Truth(rels, x)
    return any(T.sign(i, mp.mpf(t)) is None for i in range(len(rels)))


def _steady(holds, a, b):
    """The truth between two neighbouring points; it must be the same at several places."""
    T = {bool(holds(a + (b - a) * mp.mpf(q))) for q in ('0.0001', '0.03', '0.21', '0.5', '0.77', '0.96', '0.9999')}
    if len(T) != 1:
        raise NotThisKind('a point where the truth changes was missed')
    return T.pop()


def _easy(a, b, lo, hi):
    """A simple number between a and b."""
    if lo == -sp.oo:
        return sp.floor(sp.Rational(mp.nstr(b, 15))) - 1 if b != 0 else sp.Integer(-1)
    if hi == sp.oo:
        return sp.ceiling(sp.Rational(mp.nstr(a, 15))) + 1 if a != 0 else sp.Integer(1)
    for q in (1, 2, 4, 10, 100, 10000):
        c = [sp.Rational(k, q) for k in range(int(mp.floor(a * q)), int(mp.ceil(b * q)) + 1) if a + (b - a) / 20 < mp.mpf(k) / q < b - (b - a) / 20][:400]
        if c:
            return min(c, key=lambda r: abs(r - sp.Rational(mp.nstr((a + b) / 2, 15))) + abs(r) / 100)
    return sp.nsimplify(mp.nstr((a + b) / 2, 8))


# --- sets as plain intervals

def pieces(v):
    """[(where, set)] for an answer that differs to the left and to the right, or None."""
    return [tuple(q) for q in v] if isinstance(v, sp.Tuple) and v and isinstance(v[0], sp.Tuple) else None


def parts(v):
    """([(lo, hi, lo in?, hi in?)], period or None)"""
    T = None
    if isinstance(v, sp.Tuple):
        v, T = v
    if v in (sp.EmptySet, sp.S.EmptySet):
        return [], T
    if v == sp.S.Reals:
        return [(-sp.oo, sp.oo, False, False)], T
    out = []
    for s in (v.args if isinstance(v, sp.Union) else [v]):
        if isinstance(s, sp.FiniteSet):
            out += [(z, z, True, True) for z in s.args]
        elif isinstance(s, sp.Interval):
            out.append((s.start, s.end, not s.left_open, not s.right_open))
        else:
            raise NotThisKind('not a set of intervals')
    return out, T


class Member:
    """Is a number in the set?"""

    def __init__(self, v, env=None):
        self.P = [(w, Member(s)) for w, s in pieces(v)] if pieces(v) else None
        if self.P:
            self.T, self.I = max([m.T for _, m in self.P if m.T] or [None]), []
            return
        I, T = parts(v)
        self.T = number(T) if T is not None else None
        n = lambda z: mp.inf if z == sp.oo else -mp.inf if z == -sp.oo else number(z, env)
        self.I = [(n(a), n(b), p, q) for a, b, p, q in I]

    def __call__(self, t, tol=mp.mpf('1e-25')):
        with mp.workdps(40):
            for w, m in self.P or ():
                a, b = (z if abs(z) == sp.oo else number(z) for z in (w.start, w.end))
                low, high = a != -sp.oo and abs(t - a) <= tol * (1 + abs(a)), b != sp.oo and abs(t - b) <= tol * (1 + abs(b))
                if (low and not w.left_open or high and not w.right_open or not low and not high and (a == -sp.oo or t > a) and (b == sp.oo or t < b)) and m(t, tol):
                    return True
            for a, b, p, q in self.I:
                c = t - self.T * mp.floor((t - a) / self.T + tol) if self.T else t
                low, high = (mp.isfinite(z) and abs(c - z) <= tol * (1 + abs(z)) for z in (a, b))
                if low or high:
                    if p and low or q and high:
                        return True
                    if a == b:
                        continue
                    if self.T and high and any(x[2] and abs(c - self.T - x[0]) <= tol for x in self.I):
                        return True
                    continue
                if a < c < b:
                    return True
        return False

    def ends(self):
        if self.P:
            return list(dict.fromkeys(z for w, m in self.P for z in m.ends() + [number(q) for q in (w.start, w.end) if abs(q) != sp.oo]))
        return [z for a, b, _, _ in self.I for z in (a, b) if mp.isfinite(z)]


def words(v, x, tex=True):
    """x < 1 or x >= 3, in LaTeX or as plain text."""
    if pieces(v):
        S = lambda e: sp.latex(e, ln_notation=True) if tex else str(e)
        out = []
        for w, s in pieces(v):
            text = words(s, x, tex)
            if w == sp.Interval(-sp.oo, sp.oo):
                out.append(text)
                continue
            end = '%s %s %s' % ((S(x), '>' if w.left_open else (r'\ge' if tex else '>='), S(w.start)) if w.end == sp.oo else (S(x), '<' if w.right_open else (r'\le' if tex else '<='), S(w.end)))
            out.append((r'\text{for } %s:\ %s' if tex else 'for %s: %s') % (end, text))
        return (r';\quad ' if tex else '; ').join(out)
    I, T = parts(v)
    L = (lambda e: sp.latex(e.xreplace({q: sp.Float(q, 12) for q in e.atoms(sp.Float)}), ln_notation=True)) if tex else lambda e: str(e).replace('**', '^')
    lt, le, ne, join = ('<', r'\le', r'\neq', r'\quad\text{or}\quad ') if tex else ('<', '<=', '!=', ' or ')
    if not I:
        return r'\text{no real number}' if tex else 'no solution'
    n = new_counter(x.free_symbols)                             # x may be x^2 + y^2 (gr/types/domains.py)
    s = lambda z: L(z) if T is None else (lambda k: k if z == 0 else L(z) + (' + ' + k))(L(T * n))
    if [(a, b) for a, b, _, _ in I] == [(-sp.oo, sp.oo)]:
        return r'\text{every real number}' if tex else 'every real number'
    if T is None and len(I) > 1 and I[0][0] == -sp.oo and I[-1][1] == sp.oo and all(p[1] == q[0] and not p[3] and not q[2] for p, q in zip(I, I[1:])):
        return (r',\ ' if tex else ', ').join('%s %s %s' % (L(x), ne, L(p[1])) for p in I[:-1])
    out = []
    for a, b, p, q in I:
        if a == b:
            out.append('%s = %s' % (L(x), s(a)))
        elif T is not None and sp.simplify(b - a - T) == 0:
            out.append('%s %s %s' % (L(x), ne, s(a)))
        elif a == -sp.oo:
            out.append('%s %s %s' % (L(x), le if q else lt, s(b)))
        elif b == sp.oo:
            out.append('%s %s %s' % (L(x), (r'\ge' if tex else '>=') if p else '>', s(a)))
        else:
            out.append('%s %s %s %s %s' % (s(a), le if p else lt, L(x), le if q else lt, s(b)))
    return join.join(out) + ((r'\quad (%s = 0, \pm 1, \pm 2, \dots)' if tex else ' (%s any whole number)') % L(n) if T is not None else '')


def intervals(v):
    """(-oo, 1) U [3, oo) in LaTeX, or None when that says nothing new."""
    if pieces(v):
        return None
    I, T = parts(v)
    if T is not None or not I or (I[0][0], I[0][1]) == (-sp.oo, sp.oo):
        return None
    L = lambda e: sp.latex(e.xreplace({q: sp.Float(q, 12) for q in e.atoms(sp.Float)}), ln_notation=True)
    return r' \cup '.join(r'\left\{%s\right\}' % L(a) if a == b else r'\left%s%s,\ %s\right%s' % ('[' if p else '(', L(a), L(b), ']' if q else ')') for a, b, p, q in I)


def worked(p, a):
    """The steps: where the sides are equal, where one has no value, the sign between, and the answer."""
    from .worked import L, node
    from .worked import worked as of
    d, x = p.data, p.data['x']
    if d.get('domain') is not None:
        from .types.domain import steps
        return steps(p, a)
    if p.letters and 'seen' not in d:
        cases(p)
    env = next((e for e, v in d.get('seen', ()) if v == a.value), d.get('env'))
    r = solve(d['rels'], x, p.letters, env, d['gone'])
    if words(r['value'], x) != words(a.value, x):
        return []
    if r.get('split'):
        return split_steps(r, x, p)
    out = [node('The answer depends on the letters. Take the case $%s$' % ',\\ '.join(map(L, a.conditions)))] if a.conditions else []
    for (f, op), (l, _, g) in zip(d['rels'], d['shown']):
        f = to_sympy(f)
        Z = zeros(f, x, p.letters, env)
        q = equation(f, x, p.letters)
        sub = []
        if Z:
            try:
                sub = of(q, Answer(sp.FiniteSet(*Z), 'roots')) or []
            except Exception:
                sub = []
        n = next((c for z in Z for c in [counter(z, {x})] if c is not None), None)
        shown = ',\\ '.join('%s %s %s' % (L(x), '\\approx' if z.has(sp.Float) else '=', L(z.xreplace({q: sp.Float(q, 12) for q in z.atoms(sp.Float)}))) for z in Z)
        out.append(node('The two sides are equal, $%s = %s$, %s' % (L(l), L(g), 'when $%s$%s' % (shown, ', where $%s$ is any whole number' % L(n) if n is not None else '') if Z else 'for no real $%s$' % L(x)), sub))
    gone = [z for z, g in r['points'] if g]
    if gone and r['period'] is None:
        out.append(node('There is no value at $%s$' % ',\\ '.join('%s = %s' % (L(x), L(z)) for z in gone)))
    elif gone:
        out.append(node('There is no value at $%s$, and again after every whole multiple of $%s$' % (',\\ '.join('%s = %s' % (L(x), L(z)) for z in gone), L(r['period']))))
    rows, holds = [], Truth(d['rels'], x, env, d['gone'])
    for lo, hi, t, ok in r['rows']:
        where = 'For every $%s$' % L(x) if (lo, hi) == (-sp.oo, sp.oo) else 'For $%s$' % ('%s < %s' % (L(x), L(hi)) if lo == -sp.oo else '%s > %s' % (L(x), L(lo)) if hi == sp.oo else '%s < %s < %s' % (L(lo), L(x), L(hi)))
        if p.letters:
            rows.append(node('%s the inequality is %s' % (where, 'true' if ok else 'false')))
            continue
        how = []
        for (l, op, g), (f, _) in zip(d['shown'], d['rels']):
            s = holds.sign([q[0] for q in d['rels']].index(f), number(t))
            if s is None:
                how.append('one side is not a real number')
                break
            val = lambda e: mp.nstr(number(to_sympy(e).subs(x, t)), 5).rstrip('0').rstrip('.') if '.' in mp.nstr(number(to_sympy(e).subs(x, t)), 5) and 'e' not in mp.nstr(number(to_sympy(e).subs(x, t)), 5) else mp.nstr(number(to_sympy(e).subs(x, t)), 5)
            how.append('$%s %s %s$ is %s' % (val(l), TEX[op], val(g), 'true' if OPS[op](s) else 'false'))
        rows.append(node('%s, try $%s = %s$: %s' % (where, L(x), L(t), ', and '.join(how))))
    if len(rows) > 1:
        out.append(node('Between these points the inequality is either always true or always false, so one value of $%s$ decides%s' % (L(x), '' if r['period'] is None else '. One stretch of length $%s$ is enough, because everything repeats after that' % L(r['period'])), rows))
    else:
        out += rows
    ends = [(z, g) for z, g in r['points'] if not g]
    if ends and parts(r['value'])[0]:
        eq = [op for _, op in d['rels']]
        out.append(node('The points themselves %s' % ('are included where the sides are equal, because the sign is $%s$' % TEX[eq[0]] if len(set(eq)) == 1 and '=' in eq[0] else 'are left out where the sides are equal, because the sign is $%s$' % TEX[eq[0]] if len(set(eq)) == 1 else 'are tested one by one')))
    out.append(node('So the answer is $%s$' % words(r['value'], x)))
    return out


def split_steps(r, x, p):
    from .worked import L, node
    out = []
    for (g, h, op), (l, o, q) in zip(r['split'], p.data['shown']):
        if g.has(x) and h.has(x):
            out.append(node('Write $%s %s %s$ as $%s \\cdot %s %s 0$. The factor $%s$ does not repeat; it changes sign, or has no value, only at $%s$' % (
                L(l), TEX[op], L(q), '\\left(%s\\right)' % L(g) if g.is_Add else L(g), '\\left(%s\\right)' % L(h) if h.is_Add else L(h), TEX[op], L(g), ',\\ '.join('%s = %s' % (L(x), L(z)) for z, _ in r['points']))))
    flip = {'<': '>', '>': '<', '<=': '>=', '>=': '<='}
    for lo, hi, signs, v in r['rows']:
        where = '%s < %s' % (L(x), L(hi)) if lo == -sp.oo else '%s > %s' % (L(x), L(lo)) if hi == sp.oo else '%s < %s < %s' % (L(lo), L(x), L(hi))
        if signs is None:
            out.append(node('For $%s$ one side is not a real number' % where))
            continue
        need = ['$%s$ is %s, so we need $%s %s 0$' % (L(g), 'positive' if s > 0 else 'negative', L(h), TEX[op if s > 0 else flip[op]]) if g.has(x) and h.has(x) else
                '$%s %s 0$ is %s' % (L(g), TEX[op], 'true' if OPS[op](s) else 'false') if g.has(x) else '$%s %s 0$' % (L(h), TEX[op]) for s, (g, h, op) in zip(signs, r['split'])]
        out.append(node('For $%s$: %s. This gives $%s$' % (where, ', and '.join(need), words(v, x))))
    for z, gone in r['points']:
        out.append(node('At $%s = %s$ %s' % (L(x), L(z), 'one side has no value' if gone else 'the two sides are equal, so it %s' % ('belongs to the answer' if Member(r['value'])(number(z)) else 'does not belong'))))
    return out + [node('So the answer is $%s$' % words(r['value'], x))]


def why(p):
    """Why no answer was found, for the page."""
    try:
        with limit(8):
            if p.letters:
                return 'The answer depends on the letters in a way that could not be separated into simple cases.'
            solve(p.data['rels'], p.data['x'], cut=p.data['gone'])
    except NotThisKind as e:
        return 'No list of intervals was found: %s.' % e
    except (TimeUp, Exception):
        pass
    return ''

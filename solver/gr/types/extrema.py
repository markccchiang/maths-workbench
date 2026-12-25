"""Largest and smallest values:

    extrema(x^3-3*x+y^2)                                     the maxima, minima and saddle points
    extrema(x+y, [x,y], x^2+y^2=1)                           under an equation (Lagrange)
    extrema(x^2+2*y^2, [x,y], x^2+y^2<=1)                    on a region given by inequalities

The answer is a Tuple of (kind, value, point). The check tries many places close to each point and all over the region, and looks for
points that are missing; the second check is interval arithmetic over boxes (gr/extrema.py).
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import extrema as X
from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from .integral import FAIL, _commas, _conditions
from .vector import components, names

L = lambda e: sp.latex(e, ln_notation=True)
REL = re.compile(r'(<=|>=|=<|=>|≤|≥|<|>|=)')
SAME = {'≤': '<=', '≥': '>=', '=<': '<=', '=>': '>='}
TEX = {'<': '<', '>': '>', '<=': r'\le', '>=': r'\ge', '=': '='}
WORD = {'max': 'maximum', 'min': 'minimum', 'saddle': 'saddle point', 'inflection': 'neither maximum nor minimum'}


def read(t):
    body, words = split_conditions(t)
    m = re.match(r'\s*(extrema|extremum|extremes|maxmin|maximi[sz]e|minimi[sz]e)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m or is_latex(body):
        return None
    P = [q.strip() for q in _commas(m[2])]
    if not all(P):
        raise Bad('something is missing between the commas')
    if components(P[0]) is not None:
        raise Bad('extrema needs one function, not a vector')
    f = plain.read(P[0])
    xs, rest = None, P[1:]
    if rest and names(rest[0]):
        xs, rest = names(rest[0]), rest[1:]
    elif rest and re.fullmatch(r'[A-Za-z]\w*', rest[0]):
        xs, rest = [plain.read(rest[0])], rest[1:]
    eqs, ins, shown = [], [], []
    for q in rest:
        s = REL.split(q)
        if len(s) < 3 or '!' in q or not all(z.strip() for z in s[::2]):
            raise Bad('please give each condition with =, <, >, <= or >=, as in  extrema(x*y, [x,y], x^2+y^2<=1)')
        E = [plain.read(z) for z in s[::2]]
        part = [(E[i], SAME.get(op, op), E[i + 1]) for i, op in enumerate(s[1::2])]
        shown.append(part)
        for a, op, b in part:
            if op == '=':
                eqs.append(a - b)
            else:
                ins.append((b - a if op[0] == '<' else a - b, op in '<>'))
    free = f.free_symbols.union(*[e.free_symbols for e in eqs], *[e.free_symbols for e, _ in ins])
    if xs is None:
        named = [s for s in sp.symbols('x y z') if s in free]
        xs = named or ([] if len(free) != 1 else list(free))
    if not xs or not free & set(xs):
        raise Bad('please name the variables, as in  extrema(u^2+v^2, [u,v])')
    if len(xs) > 4:
        raise Bad('up to four variables, please')
    if f.has(sp.sign, sp.floor, sp.ceiling) or any(e.has(sp.Abs, sp.sign, sp.floor, sp.ceiling, sp.Max, sp.Min) for e in eqs):
        raise Bad('functions with jumps are not handled here, and neither is |...| in an equation')
    if len(eqs) >= len(xs):
        raise Bad('there are as many equations as variables; use solve([...], [...]) to find the points')
    if len(ins) > 8:
        raise Bad('up to eight inequalities, please')
    cs, whole = _conditions(words)
    own = free - set(xs)
    new, assumed, _ = settle([sp.Add(*own)] if own else [], list(cs), set(whole), None)
    new = {**new, **{x: sp.Symbol(x.name, real=True) for x in xs}}
    sub = lambda e: e.xreplace(new)
    f0 = f
    for _ in range(3):                                       # the larger of a and b is (a + b + |a - b|)/2
        f = f.replace(sp.Max, lambda *v: _pair(v, 1)).replace(sp.Min, lambda *v: _pair(v, -1))
    ins = [z for e, s in ins for z in _without_abs(sub(e), s, {new[x] for x in xs})]
    if len(X.kinks(sub(f), [new[x] for x in xs])) > 4 or any(q.args[0].has(sp.Abs) for q in sub(f).atoms(sp.Abs)):
        raise Bad('up to four |...|, not one inside the other, please')
    d = dict(typed=sub(f0), f=sub(f), xs=[new[x] for x in xs], eqs=[sp.expand(sub(e)) for e in eqs], ins=[(sp.expand(e), s) for e, s in ins],
             shown=[[(sub(a), op, sub(b)) for a, op, b in part] for part in shown])
    return Problem('extrema', t, d, [new[k] for k in sorted(own, key=str)], [type(c)(c.lhs.xreplace(new), c.rhs.xreplace(new), evaluate=False) for c in cs], assumed)


def _pair(v, s):
    a = v[0]
    for b in v[1:]:
        a = (a + b + s * sp.Abs(a - b)) / 2
    return a


def _without_abs(e, strict, xs):
    """|x| + |y| <= 1 as x + y <= 1, x - y <= 1 and so on: possible when each |...| is subtracted from the side that must be positive."""
    A = [q for q in e.atoms(sp.Abs) if q.free_symbols & xs]
    if not A and not e.has(sp.Max, sp.Min):
        return [(e, strict)]
    e = sp.expand(e)
    if e.has(sp.Max, sp.Min) or len(A) > 3 or any(not (e.coeff(q).is_negative and not e.coeff(q).free_symbols & xs) or (e - e.coeff(q) * q).has(q) for q in A):
        raise Bad('please write this condition without |...|')
    out = [e]
    for q in A:
        out = [z.xreplace({q: s * q.args[0]}) for z in out for s in (1, -1)]
    return [(z, strict) for z in out]


def show(p):
    d = p.data
    w = r',\ '.join(''.join((L(a) if i == 0 else '') + ' %s %s' % (TEX[op], L(b)) for i, (a, op, b) in enumerate(part)) for part in d['shown'])
    return r'f = %s' % L(d['typed']) + (r'\quad\text{on}\quad ' + w if w else '')


class Checker:
    def __init__(self, p, seed=7, seconds=12):
        self.p = p
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def check(self, ans):
        self.answer, self.notes, self.conds = ans.value, ans.steps, ans.conditions
        good = []
        try:
            rows = X.listed(ans.value)
            if any(k not in X.KINDS or not isinstance(at, sp.Eq) and len(at) != len(self.p.data['xs']) for k, _, at in rows):
                return Verdict('no', 'the answer has the wrong form')
            with limit(15), mp.workdps(30):
                for n_ in X.samples(self.p, 3, 29, ans.conditions):
                    bad = self.one(rows, n_)
                    if bad:
                        return Verdict('wrong', bad)
                    good.append((self.p.letters and {s: sp.Rational(str(mp.nstr(n_[s], 20))).limit_denominator(2000) for s in self.p.letters} or {}, None, None))
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL + (ZeroDivisionError,) as z:
            return Verdict('no', str(z))
        return Verdict('yes', '', good) if good else Verdict('no', 'the answer could not be tested with numbers')

    def one(self, rows, n_):
        W = X.Place(self.p, n_)
        d = self.p.data
        whole = bool(d['ins']) or bool(d['eqs']) and W.bounded()             # the largest and smallest of all, not only close by
        V = {}
        for k, y, at in rows:
            val = W.num([y])[0]
            if isinstance(at, sp.Eq):
                G = W.along(at)
                T = [t for t in (W.onto([mp.mpf(W.rng.uniform(-3, 3)) for _ in d['xs']], G) for _ in range(60)) if t is not None and W.allowed(t)][:6]
                if not T:
                    return 'no point of the curve belongs to the region'
            elif X.EVERY in sp.sympify(at).free_symbols:              # (x0 + k pi, ...) for every whole number k: a few of them
                T = [W.num(sp.sympify(at).subs(X.EVERY, j)) for j in (-2, 0, 1, 3)]
            else:
                T = [W.num(at)]
            for t in T:
                if not W.allowed(t, True):
                    return 'the point %s does not meet the conditions' % (at,)
                got = W.value(t)
                if got is None or abs(got - val) > mp.mpf('1e-18') * (1 + abs(val)):
                    return 'the function does not have the value %s there' % y
            if whole:
                if k not in ('max', 'min'):
                    return 'only the largest and smallest values were asked for'
                if abs(V.setdefault(k, val) - val) > mp.mpf('1e-18') * (1 + abs(val)):
                    return 'two different values are given for the %s' % k
            else:
                seen = W.kind(T[0])
                want = 'saddle' if k == 'inflection' else k
                if want == 'saddle' and not W.level(T[0]):
                    return 'the derivatives are not 0 at %s' % (at,)
                if seen != want:
                    return 'the values close to %s do not show a %s' % (at, k)
        with mp.workdps(16):
            if whole:
                best = self.search(W)
                if not best:
                    return 'no place in the region was found'
                for k, s in (('max', 1), ('min', -1)):
                    found, t = best[k]
                    if k in V and s * (found - V[k]) > mp.mpf('1e-9') * (1 + abs(V[k])):
                        return 'a %s value was found: about %s' % ('larger' if s > 0 else 'smaller', mp.nstr(found, 6))
                    if k not in V and not self.notes:
                        return 'the %s is missing' % k
                return self.others(W, rows, V)
            return self.missing(W, rows)

    def search(self, W):
        """The largest and smallest value reached from many places by small random moves."""
        from ..numeric import build
        n, rng = len(W.xs), random.Random(41)
        pts, rims = [], [build(e) for e, _ in W.ins] + W.K if len(W.xs) > len(W.E) + 1 else []
        for i in range(6000):
            w = (1, 3, 10, 30)[i % 4]
            t = [mp.mpf(rng.uniform(-w, w)) for _ in range(n)]
            if W.E:
                t = W.onto(t)
            if t is not None and W.allowed(t, strict=True) and W.value(t) is not None:     # inside x > 0, not just past its edge
                pts.append((W.value(t), t))
                if len(pts) >= (80 if W.E else 250):
                    break
        if not pts:
            return None
        out = {}
        for k, s in (('max', 1), ('min', -1)):
            ends = []
            from_ = []                                       # the best places, not all from the same corner
            for y, t in sorted(pts, key=lambda q: -s * q[0]):
                if len(from_) < 6 and all(max(abs(a - b) for a, b in zip(t, o)) > .25 * (1 + max(abs(z) for z in t)) for _, o in from_):
                    from_.append((y, t))
            for y, t in from_:
                w = mp.mpf('.3') * (1 + max(abs(z) for z in t))
                for _ in range(600):
                    if w < 1e-9:
                        break
                    q = [a + w * mp.mpf(rng.gauss(0, 1)) for a in t]
                    if rims and rng.random() < .4:           # slide along an edge or a corner that is close: steps inside would creep
                        z = W.onto(q, W.E + [rng.choice(rims)])
                        q = z if z is not None and max(abs(a - b) for a, b in zip(z, q)) < 4 * w else W.onto(q) if W.E else q
                    elif W.E:
                        q = W.onto(q)
                    v = W.value(q) if q is not None and W.allowed(q, strict=True) else None
                    if v is not None and s * (v - y) > 0:
                        y, t = v, q
                        w = min(3 * w, 1)                    # longer again while it helps, or it stops halfway along an edge
                    else:
                        w *= mp.mpf('.93')
                ends.append((y, t))
            out[k] = max(ends, key=lambda q: s * q[0])
            self.ends = getattr(self, 'ends', {})
            self.ends[k] = ends
        return out

    def others(self, W, rows, V):
        """The same best value at a place the answer does not name."""
        for k in V:
            P = [at for q, _, at in rows if q == k]
            from ..numeric import build
            lines = [build(at.lhs - at.rhs) for at in P if isinstance(at, sp.Eq)]
            P = [W.num(at) for at in P if not isinstance(at, sp.Eq)]
            for y, t in self.ends[k]:
                if any(abs(h(W.env(t))) < .05 for h in lines):
                    continue
                if abs(y - V[k]) < 1e-7 * (1 + abs(V[k])) and not any(max(abs(a - b) for a, b in zip(t, q)) < .02 * (1 + max(abs(z) for z in q)) for q in P):
                    return 'the same value is reached at another place, near (%s)' % ', '.join(mp.nstr(z, 5) for z in t)
        return ''

    def missing(self, W, rows):
        """Another place where every derivative is 0?"""
        from ..rootsystem import newton
        if W.E:
            return ''
        if X.kinks(W.f, W.xs):
            bad = self.corners(W, rows)
            if bad:
                return bad
        sub = {k: sp.Rational(str(mp.nstr(v, 15))) for k, v in W.n.items()}
        have = [W.num(at) for _, _, at in rows if not isinstance(at, sp.Eq)]
        lines = [(at.lhs - at.rhs).subs(sub) for _, _, at in rows if isinstance(at, sp.Eq)]
        K = X.kinks(W.f, W.xs)
        parts = [(X.smooth(W.f, K, s), s) for s in sorted(X.patterns(W, K))] if K else [(W.f, ())]
        for g, s, t in ((g, s, t) for g, s in parts for t in newton([sp.diff(g, x).subs(sub) for x in W.xs], W.xs, 60 // len(parts) + 10)):
            if any(z * sp.re(k.subs(sub).subs(dict(zip(W.xs, t)))) < 1e-6 for k, z in zip(K, s)):
                continue                                     # a point of this piece's formula outside the piece
            if any(abs(h.subs(dict(zip(W.xs, t)))) < 1e-5 for h in lines):
                continue
            if W.value(t) is not None and not any(max(abs(a - b) for a, b in zip(t, q)) < mp.mpf('1e-3') * (1 + max(abs(z) for z in q)) for q in have):
                g = [abs(mp.diff(lambda z: W.value(t[:i] + [z] + t[i + 1:]), t[i])) for i in range(len(t))]
                far = abs(W.value([mp.mpf(1) / 3] * len(t)) or 1)
                if max(abs(z) for z in t) < 30 and max(g) < 1e-9 * (1 + far) and far < 1e6 * (abs(W.value(t)) + 1e-3):
                    return 'the point near (%s) is missing' % ', '.join(mp.nstr(z, 6) for z in t)
        return ''

    def corners(self, W, rows):
        """Walk up and down from many places; every end that is higher or lower than all around it must be in the answer."""
        from ..numeric import build
        n, rng = len(W.xs), random.Random(43)
        have = {k: [W.num(at) for q, _, at in rows if q == k and not isinstance(at, sp.Eq)] for k in ('max', 'min')}
        lines = {k: [build(at.lhs - at.rhs) for q, _, at in rows if q == k and isinstance(at, sp.Eq)] for k in ('max', 'min')}
        for k, s in (('max', 1), ('min', -1)):
            for i in range(14):
                r = (2, 6)[i % 2]
                t = [mp.mpf(rng.uniform(-r, r)) for _ in range(n)]
                y, w = W.value(t), mp.mpf('.5')
                if y is None:
                    continue
                for _ in range(500):
                    if w < 1e-7 or max(abs(z) for z in t) > 30:
                        break
                    q = [a + w * mp.mpf(rng.gauss(0, 1)) for a in t]
                    if n > 1 and rng.random() < .5:
                        q = W.ridge(q, 4 * w) or q
                    v = W.value(q)
                    if v is not None and s * (v - y) > 0:
                        y, t = v, q
                    else:
                        w *= mp.mpf('.9')
                if w >= 1e-7 or max(abs(z) for z in t) > 30:
                    continue
                if any(max(abs(a - b) for a, b in zip(t, q)) < .05 for q in have[k]) or any(abs(h(W.env(t))) < .05 for h in lines[k]):
                    continue
                around = [W.value([a + mp.mpf('.02') * u / mp.sqrt(sum(z * z for z in U)) for a, u in zip(t, U)]) for U in ([mp.mpf(rng.gauss(0, 1)) for _ in t] for _ in range(60))]
                if all(v is not None and s * (y - v) > 1e-7 for v in around) and W.kind(t) == k:
                    return 'the %s near (%s) is missing' % (WORD[k], ', '.join(mp.nstr(z, 5) for z in t))
        return ''

    def last(self, numbers):
        z = X.why(self.p)
        if z:
            self.trouble.append(z)
        return numbers

    def confirm(self, verdict, seconds=9):
        verdict.note = ' '.join(self.notes)
        try:
            with limit(seconds + 6):
                W = X.Place(self.p, X.samples(self.p, 1, 31, self.conds)[0])
                rows = X.listed(self.answer)
                if X.ruled_out(W, rows, seconds):
                    whole = bool(self.p.data['ins'] or self.p.data['eqs'])
                    verdict.level = 'twice'
                    verdict.second = 'interval arithmetic over boxes, which ' + ('shows that no value on the region is larger or smaller by more than a thousandth of the range' if whole else
                                                                                'leaves no other point with all derivatives 0 where every coordinate is between −10 and 10')
        except (TimeUp, ValueError, ArithmeticError, TypeError):
            pass
        return verdict


def describe(p, a, v):
    d = p.data
    out = dict(noun='maximum or minimum', found='Found', columns=['Test', ''])
    if a is not None:
        rows = X.listed(a.value)
        rows = [(k, X.short(y), X.short(at) if isinstance(at, sp.Eq) else tuple(map(X.short, at))) for k, y, at in rows]
        W = X.Place(p, X.samples(p, 1, more=a.conditions)[0])
        whole = bool(d['ins'] or d['eqs'] and W.bounded())
        word = {'max': 'largest value', 'min': 'smallest value'} if whole else WORD
        vec = lambda at: r'\left(%s\right)' % r',\ '.join(L(z) for z in at) if len(at) > 1 else '%s = %s' % (L(d['xs'][0]), L(at[0]))
        lines, words = [], []
        for k in X.KINDS:
            for y in dict.fromkeys(y for q, y, _ in rows if q == k):
                P = [at for q, z, at in rows if q == k and z == y]
                name = lambda at: str(at.lhs) + ' = ' + str(at.rhs) if isinstance(at, sp.Eq) else '%s = %s' % (d['xs'][0], at[0]) if len(at) == 1 else '(%s)' % ', '.join(map(str, at))
                lines.append(r'\text{%s } %s\ \text{ at }\ %s' % (word[k], L(y), r',\ '.join(L(at) if isinstance(at, sp.Eq) else vec(at) for at in P)))
                words.append('%s %s at %s' % (word[k], y, ', '.join(map(name, P))))
        if not lines:
            lines, words = [r'\text{no maximum or minimum}'], ['no maximum or minimum']
        out['statement'] = show(p) + r':\\[4pt] ' .replace(r'\\[4pt] ', r'\quad ') + r';\quad '.join(lines)
        out.update(text='; '.join(words), tex=r';\quad '.join(lines))
        if not d['ins'] and not d['eqs'] and any(k in ('max', 'min') for k, _, _ in rows):
            out['more'] = ['A maximum or minimum is compared with the values close by. Further away the function may take larger or smaller values.']
    out['check'] = 'Each point meets the conditions and has the value given. Many places close by, and all over the region, show no larger or smaller value, and no missing point was found.' + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    return out


TYPE = register(ProblemType('extrema', read, show, Checker, ['vector']))

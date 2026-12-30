"""Integrals over a region given by inequalities:

    int(x*y, [x,y], x>0, y>0, x+y<1)      int(1, [x,y,z], x^2+y^2+z^2<a^2)      \\iint_{x^2+y^2\\le 1} (x^2+y^2)\\,dx\\,dy

p.data['xs'] are the variables, p.data['conds'] expressions that are positive inside. The limits are worked out in gr/areas.py,
for every set of values of the letters anew, and for the second check with the variables in another order.
"""
import re
import time

import mpmath as mp
import sympy as sp

from .. import areas, latex, nested, plain, quad
from ..clock import TimeUp, limit
from ..latex import Bad
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import settle
from .inequality import SAME, SIGN, TEX
from .integral import FAIL, NEEDED, Checker as One, tex
from .multiple import number, whole

OPS = {'<': 1, '<=': 1, '>': -1, '>=': -1}


def read(body, words, t, commas, conditions, is_latex):
    """Called by the reader of integrals; None when no region is given."""
    if is_latex:
        got = from_latex(body, commas)
        if got is None:
            return None
        f, xs, rels, side = got
    else:
        inner = whole(body)
        if inner is None:
            return None
        P = [q.strip() for q in commas(inner)]
        if len(P) > 1 and all(len(SIGN.split(q)) > 2 and q[:1] not in '([' for q in P[1:]):          # int(x*y, x>0, y>0, x+y<1): without [x,y]
            used = set(re.findall(r'(?<![^\W\d_])[xyz](?![^\W\d_])', ' '.join(P[1:])))
            if len(used) > 1:
                P.insert(1, '[%s]' % ','.join(sorted(used | set(re.findall(r'(?<![^\W\d_])[xyz](?![^\W\d_])', P[0])))))
        if len(P) < 2 or not re.fullmatch(r'[\[(]\s*[^\W\d_]+\s*(,\s*[^\W\d_]+\s*)*[\])]', P[1]) or P[1][0] == '(' and len(P) > 2 and not SIGN.search(P[2]):
            return None
        xs = [plain.read(z) for z in P[1][1:-1].split(',')]
        rels, side = [], plain.read
        f = plain.read(P[0])
        for q in P[2:]:
            rels.append(q)
    own = []
    if words:                                                # int(f, [x,y]) for x^2+y^2<1, a>0
        names = {str(x) for x in xs}
        rest = []
        for q in commas(re.sub(r'\band\b', ',', words)):
            (rels if SIGN.search(q) and names & set(re.findall(r'[^\W\d_]+', q)) and not is_latex else rest).append(q)
        words = ','.join(rest)
    if not all(x.is_Symbol for x in xs) or len(set(xs)) < len(xs):
        raise Bad('please name two or three different letters, as in  int(x*y, [x,y], x^2+y^2<1)')
    if not 2 <= len(xs) <= 3:
        raise Bad('a region needs two or three variables; for one, please type  int(f, x, from, to)')
    shown = []
    for q in rels:
        s = SIGN.split(q.strip())
        if len(s) < 3 or '=' in ''.join(s[::2]) or '!' in q:
            raise Bad('each part of the region must be an inequality with <, >, <= or >=, as in  x^2+y^2<1')
        E = [side(z) if z.strip() else None for z in s[::2]]
        if None in E:
            raise Bad('one side of %s is empty' % q.strip())
        part = [(E[i], SAME.get(op, op), E[i + 1]) for i, op in enumerate(s[1::2])]
        if any(set(xs) & (a - b).free_symbols for a, _, b in part):
            shown.append(part)
        else:
            own += [{'<': sp.Lt, '<=': sp.Le, '>': sp.Gt, '>=': sp.Ge}[op](a, b, evaluate=False) for a, op, b in part]
    if not shown:
        raise Bad('please give the region by inequalities, as in  int(x*y, [x,y], x>0, y>0, x+y<1)')
    if sum(map(len, shown)) > 10:
        raise Bad('up to ten inequalities, please')
    cs, full = conditions(words)
    return make(f, xs, shown, own + list(cs), full, t)


def from_latex(body, commas):
    m = re.match(r'\s*\\(iint|iiint|int)(?![A-Za-z])\s*(?:\\limits)?\s*_', body)
    if not m:
        return None
    i, d = m.end(), 0
    while i < len(body) and body[i].isspace():
        i += 1
    if i >= len(body) or body[i] != '{':
        return None
    for j in range(i, len(body)):
        d += (body[j] == '{') - (body[j] == '}')
        if d == 0:
            break
    region, rest = body[i + 1:j], body[j + 1:]
    region = re.sub(r'\\substack\s*\{(.*)\}\s*$', r'\1', region.strip(), flags=re.S).replace(r'\\', ',')
    for a, b in ((r'\\(?:leqslant|leq|le)(?![A-Za-z])', '<='), (r'\\(?:geqslant|geq|ge)(?![A-Za-z])', '>='), (r'\\lt(?![A-Za-z])', '<'), (r'\\gt(?![A-Za-z])', '>'), (r'\\(?:,|;|!|quad|qquad)', ' ')):
        region = re.sub(a, b, region)
    if not SIGN.search(region):
        return None
    rest = re.sub(r'\\(?:,|;|!|:|quad(?![A-Za-z]))', ' ', rest)
    rest = re.sub(r'\\(?:mathrm|text|operatorname)\s*\{\s*d\s*\}', ' d', rest).rstrip(' .,')
    xs, n = [], {'iint': 2, 'iiint': 3, 'int': 2}[m[1]]
    while True:
        q = re.search(r'(?<![A-Za-z\\])d\s*(\\?[A-Za-z]+)\s*$', rest)
        if not q or len(xs) == 3:
            break
        if q[1] in ('A', 'V') and not xs:
            xs, rest = ['x', 'y', 'z'][:2 if q[1] == 'A' else 3][::-1], rest[:q.start()]
            break
        xs.append(q[1])
        rest = rest[:q.start()].rstrip()
    if len(xs) < n:
        raise Bad('please end with one d for each variable, as in  dx dy')
    side = lambda z: latex.read(z, absorb='var')
    return side(rest) if rest.strip() else sp.Integer(1), [side(x) for x in xs[::-1]], [q for q in commas(region) if q.strip()], side


def make(f, xs, shown, cs=(), full=(), text=''):
    f = sp.sympify(f)
    if f.has(sp.zoo, sp.nan):
        raise Bad('the integrand is undefined')
    rels = [q for part in shown for q in part]
    names = set().union(f.free_symbols, *[(a - b).free_symbols | a.free_symbols | b.free_symbols for a, _, b in rels], *[c.free_symbols for c in cs]) - set(xs)
    new, assumed, _ = settle([sp.Add(*names)], list(cs), set(full), None)
    S = {**new, **{x: sp.Symbol(x.name, real=True) for x in xs}}
    to = lambda e: e.xreplace(S)
    cs = [type(c)(to(c.lhs), to(c.rhs), evaluate=False) for c in cs]
    shown = [[(to(a), op, to(b)) for a, op, b in part] for part in shown]
    conds = [(b - a) * OPS[op] for part in shown for a, op, b in part]
    conds = [c for c in conds if c not in (sp.oo,)]
    X = [S[x] for x in xs]
    return Problem('region', text, dict(f=to(f), xs=X, x=X[0], conds=conds, shown=shown), [new[k] for k in sorted(new, key=str)], cs, assumed)


def show(p):
    L = lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    d = p.data
    parts = [L(q[0][0]) + ''.join(' %s %s' % (TEX[op], L(b)) for _, op, b in q) for q in d['shown']]
    under = parts[0] if len(parts) == 1 else r'\substack{%s}' % r' \\ '.join(parts)
    return r'\%s_{%s} %s%s' % ('iint' if len(d['xs']) == 2 else 'iiint', under, tex(d['f']), ''.join(r'\,\mathrm{d}%s' % L(x) for x in d['xs']))


UNSURE = 'has no value of its own: taken in another order, the variables give another number, which happens only when the integral of the absolute value is infinite'
SOME = 'For some values of the letters the region is empty. A condition that rules this out, typed after "for" (as in  for a>b), may lead to a formula.'
EMPTY = 'No point meets all the inequalities, so the region is empty and the integral is 0.'


class Checker(One):
    """Compares answers with the integral worked out numerically (gr/nested.py), over limits found anew for each sample."""

    def __init__(self, p, seed=7, seconds=25):
        super().__init__(p, seed, seconds)
        self.ways, self.again, self.none, self.conflict, self.spent = None, {}, set(), False, 0

    def prepare(self, n=NEEDED):
        return [] if self.conflict else super().prepare(n)

    @property
    def empty(self):
        """Was the region empty for every sample?"""
        done = [v for v, y, _ in self.done if y is not None]
        return bool(done) and len(self.none) >= len(done)

    def descriptions(self, v):
        """Ways to describe the region with these values of the letters, the best one for numbers first."""
        d = self.p.data
        if self.ways is None:
            self.ways = areas.other_coordinates(d['f'], d['conds'], d['xs'], [s.name for s in self.p.letters])
        S = dict(v)
        for w in self.ways:
            yield w['name'], lambda w=w: areas.Round(w, S).describe(most=24)
        R = areas.Region(d['f'], d['conds'], d['xs'], S, True)
        for cut in (False, True):
            for o in areas.orders(d['xs']):
                yield (o, cut), lambda o=o, cut=cut: R.describe(o, 60, cut)

    def total(self, parts, v, rule):
        y = e = size = mp.mpf(0)
        for f, M in parts:
            r = rule(f, M, number(v))
            y, e, size = y + r[0], e + r[1], size + (r[2] if len(r) > 2 else abs(r[0]))
        return y, e, size

    def calculate(self, v, seconds=None):
        for w, y, e in self.done:
            if w == v:
                return y, e
        y = e = None
        key, t0 = tuple(sorted(v.items(), key=str)), time.time()
        try:
            with limit(min(seconds or self.seconds, max(4, 60 - self.spent))):
                for name, h in self.descriptions(v):
                    try:
                        with limit(9):
                            parts = h()
                            if not parts:
                                self.none.add(key)
                            y, e, size = self.total(parts, v, nested.first)
                        y, e = (mp.mpf(0), mp.mpf(0)) if abs(y) <= max(3 * e, 1e-13 * size) else (y, e / abs(y))
                        self.again[key] = name
                        break
                    except (areas.NoLimits, quad.Unsure, nested.Flat) + FAIL as z:
                        self.trouble.append(str(z) or type(z).__name__)
                        y = e = None
                    except TimeUp:
                        self.trouble.append('the numerical calculation took too long')
                        y = e = None
                        if time.time() - t0 > .9 * min(seconds or self.seconds, max(4, 60 - self.spent)):
                            raise
        except quad.Diverges as z:
            self.divergent += 1
            self.trouble.append('diverges: %s' % z)
        except TimeUp:
            self.trouble.append('the numerical calculation took too long')
        self.spent += time.time() - t0
        self.done.append((v, y, e))
        return y, e

    def check(self, ans, quick=False):
        v = super().check(ans, quick)
        if v.level == 'yes' and self.empty:
            v.note = EMPTY
        return v

    def confirm(self, verdict, seconds=15):
        """Again with the limits for the variables in another order, and another rule."""
        if self.empty:
            return verdict
        for v, y, r in verdict.samples[:2]:
            key = tuple(sorted(v.items(), key=str))
            if key not in self.again:
                continue
            got = self.again.get((key, 2))
            if got is None:
                got, cut, found = [], False, False             # cut short by the time: not kept, so a later call with more time tries again
                try:
                    with limit(seconds):
                        used = self.again[key]
                        same = lambda n: isinstance(n, tuple) and isinstance(used, tuple) and n[0] == used[0]
                        ways = [(name, h) for name, h in sorted(self.descriptions(v), key=lambda q: same(q[0]))      # the same order last
                                if not (name == used and (not isinstance(name, str) or name != 'cylindrical'))]
                        # each way first for half a second, a sixth of the time at most in all, as one of them is often far
                        # quicker than the rest; then those that ran out of time again, each for most of what is left: a 3-D
                        # one in other coordinates takes 4-5 s, and nearly twice that on a slower machine
                        start, later, found = time.monotonic(), [], False
                        for rounds, wait in ((ways, .5), (later, 12)):
                            for name, h in list(rounds):
                                if rounds is ways and time.monotonic() - start > seconds / 6:
                                    later.append((name, h))
                                    continue
                                try:
                                    with limit(min(wait, seconds)):
                                        z, e, size = self.total(h(), v, lambda *q: nested.second(*q, False))
                                except TimeUp:
                                    if rounds is ways:
                                        later.append((name, h))
                                    else:
                                        cut = True
                                    continue
                                except (areas.NoLimits, quad.Unsure, quad.Diverges, nested.Flat) + FAIL:
                                    continue
                                got.append((name, z, e, size))
                                if abs(z - r) <= max(1e-8 * max(abs(r), 1e-2 * size), 2 * e):
                                    found = True
                                    break
                            if found:
                                break
                except TimeUp:
                    cut = True
                except Exception:
                    pass
                if found or not cut:
                    self.again[key, 2] = got
            for name, z, e, size in got:
                if abs(z - r) <= max(1e-8 * max(abs(r), 1e-2 * size), 2 * e):
                    how = name + ' coordinates' if isinstance(name, str) else 'the limits worked out again for another order of the variables'
                    verdict.level, verdict.second = 'twice', "Gauss's rule, with " + how
                    return verdict
                if abs(z - r) > 1e-3 * max(abs(r), 1e-2 * size) and e < 1e-5 * max(abs(z), 1e-2 * size):
                    self.conflict, self.divergent = True, self.divergent + 1
                    self.trouble.append(UNSURE)
                    return Verdict('no', UNSURE, verdict.samples)
        return verdict

    def last(self, numbers):
        """No formula was found. Is the number the same for another order of the variables?"""
        if numbers:
            self.confirm(Verdict('yes', '', [(v, y, y) for v, y in numbers]))
        return self.prepare()


def describe(p, a, v):
    return dict(noun='integral', columns=['Integral computed', 'Answer'])


TYPE = register(ProblemType('region', lambda t: None, show, Checker, ['layers', 'turned']))      # read by the reader of integrals

"""Double and triple integrals, with both limits of every variable:

    int(int(x*y, y, 0, x), x, 0, 1)      int(x*y, (y,0,x), (x,0,1))      int(x*y, y=0..x, x=0..1)
    int_0^1 int_0^x x*y dy dx            \\int_0^1\\int_0^x xy\\,dy\\,dx

The inner integral is the one written inside; in the lists the inner variable comes first. p.data['lims'] holds
(variable, from, to) from the outermost to the innermost.
"""
import re
import time

import mpmath as mp
import sympy as sp

from .. import latex, nested, plain, quad, regions
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate
from ..problem import Problem, ProblemType, register
from ..reader import settle
from .integral import FAIL, Checker as One, tex

SIGNS = re.compile(r'∫|∬|∭|\\i{1,3}nt(?![A-Za-z])|(?<![A-Za-z])int(?:egral)?(?=\s*_)')
MOST = 3


def name(t):
    return r'\s*(?:int|integrate|integral)\s*\(' + t


def whole(t):
    """What is inside int( ... ) when that is all of t, else None."""
    m = re.match(name(r'(.*)\)\s*$'), t, re.S | re.I)
    if not m:
        return None
    d = 1
    for c in m[1]:
        d += (c == '(') - (c == ')')
        if d == 0:
            return None
    return m[1]


def read(body, words, t, commas, conditions, is_latex):
    """Called by the reader of integrals; None when there is only one integral."""
    if is_latex:
        got = from_signs(body, lambda z: latex.read(z, absorb='var'), True)
    else:
        got = from_command(body, commas) or from_signs(body, plain.read, False)
    if got is None:
        return None
    f, L = got                                               # L: innermost first
    if len(L) > MOST:
        raise Bad('up to three integrals inside one another, please')
    xs = [x for x, _, _ in L]
    if not all(x.is_Symbol for x in xs):
        raise Bad('the variable of integration must be a letter')
    if len(set(xs)) < len(xs):
        raise Bad('each integral needs a variable of its own')
    for k, (x, a, b) in enumerate(L):
        inside = (a.free_symbols | b.free_symbols) & set(xs[:k + 1])
        if inside:
            raise Bad('the limits for %s contain %s, which is %s' % (x, min(inside, key=str), 'the variable itself' if x in inside else 'integrated further inside; perhaps the integrals are in the wrong order'))
    cs, full = conditions(words)
    return make(f, L[::-1], cs, full, t)


def from_command(body, commas):
    L, rest = [], body
    while True:
        inner = whole(rest)
        if inner is None:
            break
        P = [q.strip() for q in commas(inner)]
        f, P = P[0], P[1:]
        if not P:
            return None
        pairs = []
        if all(re.match(r'[(\[].*[)\]]$', q, re.S) for q in P):                          # (y,0,x), (x,0,1)
            pairs = [commas(q[1:-1]) for q in P]
        elif all('..' in q and '=' in q for q in P):                                      # y=0..x, x=0..1
            pairs = [[q.split('=')[0]] + q.split('=', 1)[1].split('..') for q in P]
        elif len(P) % 2 == 0 and all('=' in q and '..' not in q for q in P[::2]):          # y=0, x, x=0, 1
            pairs = [P[i].split('=') + [P[i + 1]] for i in range(0, len(P), 2)]
        elif len(P) % 3 == 0:                                                             # y, 0, x, x, 0, 1
            pairs = [P[i:i + 3] for i in range(0, len(P), 3)]
        elif len(P) == 1:
            pairs = [[P[0]]]
        if whole(f) is None and not L and len(pairs) < 2:
            return None                                       # one integral only
        if not pairs or any(len(q) != 3 for q in pairs):
            raise Bad('a double integral needs both limits for each variable, as in  int(int(x*y, y, 0, x), x, 0, 1)')
        L = [tuple(plain.read(z) for z in q) for q in pairs] + L
        rest = f
    if not L:
        return None
    if re.search(name(''), rest, re.I):
        raise Bad('please type the inner integral alone as the first part, with everything else inside it')
    return plain.read(rest), L


def group(t, i):
    """The limit that starts at t[i]: ( ... ), { ... } or one run of characters. Returns it and where it ends."""
    while i < len(t) and t[i].isspace():
        i += 1
    if i < len(t) and t[i] in '({':
        d = 0
        for j in range(i, len(t)):
            d += (t[j] in '({') - (t[j] in ')}')
            if d == 0:
                return t[i + 1:j], j + 1
        raise Bad('a bracket is not closed')
    m = re.compile(r'\\[A-Za-z]+(?:\s*\{[^{}]*\})*|[^\s^_\\{}]').match(t, i) if '\\' in t else re.compile(r'[+-]?[\w.]+(?:\([^()]*\))?(?:[*/+-][\w.]+(?:\([^()]*\))?)*').match(t, i)
    if not m:
        raise Bad('cannot read the limits')
    return m[0], m.end()


def from_signs(t, reader, tex_):
    """int_0^1 int_0^x f dy dx, with the differentials at the end (or each directly after its own integral's content)."""
    signs = list(SIGNS.finditer(t))
    count = sum(3 if m[0] in ('∭', '\\iiint') else 2 if m[0] in ('∬', '\\iint') else 1 for m in signs)
    if count < 2:
        return None
    if count > len(signs):
        raise Bad('please give the limits of each variable, as in  int(int(x*y, y, 0, x), x, 0, 1)')
    if tex_:
        t = re.sub(r'\\(?:,|;|!|:|limits(?![A-Za-z])|displaystyle(?![A-Za-z])|quad(?![A-Za-z])|left(?=\s*[(\[])|right(?=\s*[)\]]))', ' ', t)
        t = re.sub(r'\\(?:mathrm|text|operatorname)\s*\{\s*d\s*\}', ' d', t)
    lims, i = [], 0
    while True:
        m = re.compile(r'[\s(\[]*').match(t, i)
        s = SIGNS.match(t, m.end())
        if not s:
            break
        i, got = s.end(), {}
        for _ in range(2):
            m = re.compile(r'\s*(\^|_|to\b)').match(t, i)
            if m:
                z, i = group(t, m.end())
                got['b' if m[1] in ('^', 'to') else 'a'] = z
        if len(got) != 2:
            raise Bad('a double integral needs both limits for each variable')
        lims.append((got['a'], got['b']))
    if len(lims) != len(signs):
        raise Bad('please type the integral signs one after the other, and everything else after them')
    rest, xs = t[i:].rstrip(' .,'), []
    while len(xs) < len(lims):                                # ... dy dx, from the end
        m = re.search(r'(?<![A-Za-z\\])d\s*(\\?[A-Za-zα-ω]+)[\s)\]]*$', rest)
        if not m:
            raise Bad('please end with one d for each variable, as in  dy dx')
        xs.append(m[1].lstrip('\\'))
        rest = rest[:m.start()].rstrip(' ,')
    while rest.count('(') > rest.count(')') and re.match(r'\s*\(', rest):              # int_0^1 ( int_0^x ... dy ) dx
        rest = re.sub(r'^\s*\(', '', rest)
    f = reader(rest) if rest.strip() else sp.Integer(1)
    L = [(reader(x if not tex_ or len(x) == 1 else '\\' + x), reader(a), reader(b)) for x, (a, b) in zip(xs, lims)]
    return f, L[::-1]


def make(f, L, cs=(), full=(), text=''):
    """L from the outermost to the innermost."""
    f = sp.sympify(f)
    L = [tuple(map(sp.sympify, q)) for q in L]
    if f.has(sp.zoo, sp.nan):
        raise Bad('the integrand is undefined')
    xs = [x for x, _, _ in L]
    names = set().union(f.free_symbols, *[a.free_symbols | b.free_symbols for _, a, b in L], *[c.free_symbols for c in cs]) - set(xs)
    if any(c.free_symbols & set(xs) for c in cs):
        raise Bad('the region is given by the limits; conditions can only hold other letters')
    new, assumed, _ = settle([sp.Add(*names)], list(cs), set(full), None)
    S = {**new, **{x: sp.Symbol(x.name, real=True) for x in xs}}
    to = lambda e: e.xreplace(S)
    cs = [type(c)(to(c.lhs), to(c.rhs), evaluate=False) for c in cs]
    L = [(S[x], to(a), to(b)) for x, a, b in L]
    return Problem('multiple', text, dict(f=to(f), lims=L, x=L[0][0]), [new[k] for k in sorted(new, key=str)], cs, assumed)


def show(p):
    return written(p.data['f'], p.data['lims'])


def written(f, L):
    L_ = lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    return ''.join(r'\int_{%s}^{%s} ' % (L_(a), L_(b)) for _, a, b in L) + tex(f) + ''.join(r'\,\mathrm{d}%s' % sp.latex(x) for x, _, _ in L[::-1])


class Checker(One):
    """Compares answers with the integral worked out numerically, one variable after the other (gr/nested.py)."""

    def __init__(self, p, seed=7, seconds=20):
        super().__init__(p, seed, seconds)
        self.spent = 0
        self.waved = False                       # was the inner integral's formula needed?
        self.again = {}                          # (which sample, turned?) -> second calculation

    def calculate(self, v, seconds=None):
        for w, y, e in self.done:
            if w == v:
                return y, e
        d = self.p.data
        y = e = None
        t0, most = time.time(), min(seconds or self.seconds, max(3, 24 - self.spent))
        endless = len(d['lims']) == 2 and any(sp.oo in (b, -a) for _, a, b in d['lims']) and d['f'].has(sp.sin, sp.cos, sp.besselj)
        again = self.waved
        if not again:
            try:
                with limit(min(most, 5) if endless else most):
                    y, e, size = nested.first(d['f'], d['lims'], number(v))
                    y, e = (mp.mpf(0), mp.mpf(0)) if abs(y) <= max(3 * e, 1e-13 * size) else (y, e / abs(y))
            except quad.Diverges as z:
                y = None
                self.divergent += 1
                self.trouble.append('diverges: %s' % z)
            except TimeUp:
                y = None
                again = endless
                self.trouble.append('the numerical calculation took too long')
            except (quad.Unsure, nested.Flat) + FAIL as z:
                y = None
                again = endless
                self.trouble.append(str(z) or type(z).__name__)
        if again and y is None:
            try:
                with limit(most):
                    y, e = waves(self.p, d['lims'], v)
                    self.waved = True
            except (TimeUp, regions.NoRoute, quad.Unsure, quad.Diverges, nested.Flat) + FAIL:
                y = None
        self.spent += time.time() - t0
        self.done.append((v, y, e))
        return y, e

    def repeat(self, v, turned, seconds):
        k = (tuple(sorted(v.items(), key=str)), turned)
        if k not in self.again:
            try:
                with limit(seconds):
                    self.again[k] = nested.second(self.p.data['f'], self.p.data['lims'], number(v), turned)
            except TimeUp:
                return None, None                   # not kept: a later call with more time tries again
            except Exception:
                self.again[k] = (None, None)
        return self.again[k]

    def confirm(self, verdict, seconds=9):
        """Again from the unit square, with the variables the other way round and another rule."""
        if self.waved:
            L = self.p.data['lims']
            if any(q.free_symbols & {x for x, _, _ in L} for _, a, b in L for q in (a, b)):
                return verdict
            for v, y, r in verdict.samples[:1]:
                try:
                    with limit(2 * seconds):
                        z, e = waves(self.p, L[::-1], v)
                except (TimeUp, regions.NoRoute, quad.Unsure, quad.Diverges, nested.Flat) + FAIL:
                    return verdict
                if abs(z - r) <= max(1e-8, 2 * e) * max(abs(r), 1e-9):
                    verdict.level, verdict.second = 'twice', 'the same calculation with the variables in the opposite order'
                elif abs(z - r) > 1e-3 * abs(r):
                    verdict.note = 'The order matters here: with the variables taken in the opposite order the value is about %s. This happens only when the integral of the absolute value is infinite.' % mp.nstr(z, 8)
            return verdict
        for v, y, r in verdict.samples[:2]:
            near = lambda z, e: abs(z - r) <= max(1e-8 * max(abs(r), 1e-9), 2 * e, 1e-12 if r == 0 else 0)
            z, e = self.repeat(v, True, seconds)
            if z is not None and near(z, e):
                verdict.level, verdict.second = 'twice', "Gauss's rule, with the variables taken in the opposite order"
                return verdict
            w, g = self.repeat(v, False, seconds)            # the order may matter, or be out of reach that way round
            if w is not None and near(w, g):
                verdict.level, verdict.second = 'twice', "Gauss's rule, in the same order"
                if z is not None and abs(z - r) > 1e-3 * abs(r) and e < 1e-5 * abs(z):
                    verdict.note = 'The order matters here: with the variables taken in the opposite order the value is about %s. This happens only when the integral of the absolute value is infinite.' % mp.nstr(z, 8)
                return verdict
        return verdict


def waves(p, L, v):
    """(value, relative error) when the integrand is a wave that fades too slowly for a rule in two variables: the inner integral gets
    a formula, which must agree with numbers at six places, and the outer one is then an ordinary integral with a wave."""
    S = {k: sp.Rational(int(z.p), int(z.q)) for k, z in v.items()}
    f = p.data['f'].subs(S)
    (x, a, b), (y, c, d) = [(q, lo.subs(S), hi.subs(S)) for q, lo, hi in L]
    total = err = mp.mpf(0)
    for lo, hi in ([(a, sp.Integer(0)), (sp.Integer(0), b)] if (a, b) == (-sp.oo, sp.oo) else [(a, b)]):
        q = Problem('multiple', '', dict(f=f, lims=[(x, lo, hi), (y, c, d)], x=x), [], [], [])
        W = regions.Work(q, 8)
        X = W.sign_of(x, lo, hi)
        g = next(iter(regions.one(W, f.subs(x, X), y, c.subs(x, X), d.subs(x, X), [(X, lo, hi)], 7)), None)
        if g is None:
            raise regions.NoRoute
        u, w = (float(sp.N(z)) if abs(z) != sp.oo else None for z in (lo, hi))
        for t in ('0.043', '0.31', '0.57', '0.82', '0.967', '0.71'):
            t = sp.Rational(t)
            at = sp.nsimplify(t / (1 - t)) + lo if w is None and u is not None else hi - t / (1 - t) if u is None else lo + t * (hi - lo)
            z, e = quad.integrate(f.subs(x, at), y, c.subs(x, at), d.subs(x, at))
            if abs(mp.mpmathify(sp.N(g.subs(X, at), 25)) - z) > max(1e-9, 30 * e) * max(abs(z), 1e-9):
                raise regions.NoRoute
        z, e = quad.integrate(g, X, lo, hi)
        total, err = total + z, err + e * abs(z)
    return total, err / max(abs(total), mp.mpf('1e-30'))


def number(v):
    return {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}


def describe(p, a, v):
    return dict(noun='integral', columns=['Integral computed', 'Answer'])


TYPE = register(ProblemType('multiple', lambda t: None, show, Checker, ['layers', 'turned']))      # read by the reader of integrals

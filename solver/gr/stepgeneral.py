"""Check what worked steps say, for every kind of problem but differential equations (those have gr/stepcheck.py).

    check(problem, worked) -> [(verdict, step text, reason)]      verdict 'right', 'wrong' or 'unread'

Each formula of a step that states A = B (or a chain A = B = C) is read back from the LaTeX the reader sees, and the two sides are
compared at random values of their letters: the problem's letters meet its conditions, the variable is put at a few places. A definite
integral on one side is calculated numerically. The reader is trusted only with a known set of commands: a formula with anything else,
with a named function applied (f(x), F(k)), or one that only names a value (n = 2, u = kx) is 'unread', never 'right'.

A statement is 'right' when the sides agree at two places or more and differ at none. It is 'wrong' only when they differ at every place
where both have a value, at three places or more, and only when it can be meant as an identity: in a problem whose steps state
identities (integrals, sums, transforms, limits, derivatives, simplifying), with no differential (du = 2x dx) and no letter but those
of the problem and its variable. A letter brought in by the steps (u = x^2, the n of a Fourier series, which is whole) may be tied by
words the reader cannot follow, and an identity that holds on one branch (ln|x| and ln x) differs somewhere: such statements are 'unread'.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .latex import read as latex, split_top

DIGITS = 25
TRUSTED = {'frac', 'dfrac', 'left', 'right', 'sqrt', 'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'sinh', 'cosh', 'tanh', 'coth',
           'arcsin', 'arccos', 'arctan', 'operatorname', 'log', 'ln', 'exp', 'pi', 'cdot', 'infty', 'Gamma', 'zeta', 'int', 'mathrm',
           'quad', 'qquad', 'sum', 'binom'}
NAMED = {'asinh', 'acosh', 'atanh', 'acoth', 'asin', 'acos', 'atan', 'acot', 'sech', 'csch', 'arsinh', 'arcosh', 'artanh'}
KNOWN_CALLS = {'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'sinh', 'cosh', 'tanh', 'coth', 'ln', 'log', 'exp', 'Gamma', 'zeta', 'sqrt'}


IDENTITIES = {'indefinite', 'integral', 'sum', 'transform', 'ilaplace', 'limit', 'derivative', 'series', 'simplify', 'expand', 'factor',
              'multiple', 'region', 'fourierseries', 'vector'}


class Unread(Exception):
    pass


def maths(t):
    return re.findall(r'\$([^$]+)\$', t)


def braced(t, i):
    """The text inside the braces that open at t[i], and the index after them; a single character when there is no brace."""
    if t[i] != '{':
        return t[i], i + 1
    depth = 0
    for j in range(i, len(t)):
        depth += {'{': 1, '}': -1}.get(t[j], 0)
        if depth == 0:
            return t[i + 1:j], j + 1
    raise Unread('unbalanced braces')


def trusted(t):
    """Raise Unread unless every command and every function applied is one the reader takes as meant."""
    for c in re.findall(r'\\([A-Za-z]+)', t):
        if c not in TRUSTED:
            raise Unread('\\%s' % c)
    for name in re.findall(r'\\operatorname\{([A-Za-z]+)\}', t):
        if name not in NAMED:
            raise Unread('\\operatorname{%s}' % name)
    for m in re.finditer(r'(?<![\\A-Za-z])([A-Za-z])(\'*)\s*(\\left\(|\()', t):        # f(x), F'(s): a function the reader would read as a product
        raise Unread('%s%s( ... )' % (m[1], m[2]))
    if re.search(r'\\frac\{d\^?\{?\d*\}?\}\{d', t) or re.search(r'\\frac\{\\partial', t):
        raise Unread('a derivative')
    if "'" in t:
        raise Unread('a prime')


def integrals(t):
    """t with each definite integral in it replaced by a name Z_n, and [(name, body, variable, lower, upper)] as LaTeX."""
    out, parts, i, n = '', [], 0, 0
    while True:
        j = t.find('\\int', i)
        if j < 0:
            return out + t[i:], parts
        if not t.startswith('\\int_', j):
            raise Unread('an integral without limits')
        lo, k = braced(t, j + 5)
        if k >= len(t) or t[k] != '^':
            raise Unread('limits')
        hi, k = braced(t, k + 1)
        depth, m = 0, None
        for q in range(k, len(t)):
            depth += {'{': 1, '}': -1}.get(t[q], 0)
            if depth == 0:
                m = re.match(r'\\,\s*d\s*([A-Za-z])(?![A-Za-z])', t[q:])
                if m:
                    break
            if depth < 0:
                break
        if not m:
            raise Unread('the end of an integral')
        body = t[k:q]
        if '\\int' in body:
            raise Unread('an integral inside an integral')
        n += 1
        name = 'Z_{%d}' % n
        out += t[i:j] + ' ' + name + ' '
        parts.append((sp.Symbol('Z_%d' % n), body, m[1], lo, hi))
        i = q + m.end()


def side(t):
    """A side of an equation: (expression with Z_n in place of its integrals, [(Z_n, body, variable, lower, upper)])."""
    trusted(t)
    text, parts = integrals(t)
    return read(text), [(z, read(body), sp.Symbol(v), read(lo), read(hi)) for z, body, v, lo, hi in parts]


def read(t):
    try:
        e = latex(t)
    except Exception as z:
        raise Unread('%s (%s)' % (t[:60], type(z).__name__))
    if e.has(sp.Integral, sp.Derivative, sp.Limit) and not isinstance(e, sp.Integral):
        raise Unread('an integral, derivative or limit inside')
    return e


def symbols_of(s):
    e, parts = s
    out = e.free_symbols - {z for z, *_ in parts}
    for _, body, v, lo, hi in parts:
        out |= (body.free_symbols - {v}) | lo.free_symbols | hi.free_symbols
    return out


def bare(t):
    """Does a side only name something: a letter, a letter with a subscript, or a letter with a number (n = 2)?"""
    return re.fullmatch(r'\s*[A-Za-z](_\{?[A-Za-z0-9]+\}?)?\s*', t) is not None


def value(s, at):
    from . import quad
    e, parts = s
    w = {}
    for z, body, v, lo, hi in parts:
        u = {q: y for q, y in at.items() if q != v}
        y, _ = quad.integrate(body.xreplace(u), v, lo.xreplace(u), hi.xreplace(u))
        w[z] = sp.Float(mp.re(y), DIGITS) + sp.I * sp.Float(mp.im(y), DIGITS) if isinstance(y, mp.mpc) else sp.Float(y, DIGITS)
    e = e.xreplace(at).xreplace(w)
    if e.free_symbols:
        raise Unread('the letters %s are left' % ', '.join(sorted(map(str, e.free_symbols))))
    with mp.workdps(DIGITS):
        z = sp.N(e, DIGITS)
    if z.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or not z.is_number:
        raise ZeroDivisionError
    return complex(z)


def mentioned(o, depth=0):
    """The symbols anywhere in the data of a problem."""
    if depth > 6:
        return set()
    if isinstance(o, sp.Basic):
        return o.free_symbols if not isinstance(o, sp.Symbol) else {o}
    if isinstance(o, dict):
        return set().union(set(), *[mentioned(v, depth + 1) for v in o.values()])
    if isinstance(o, (list, tuple, set)):
        return set().union(set(), *[mentioned(v, depth + 1) for v in o])
    return set()


class Places:
    """Values for the letters of a step: those of the problem meet its conditions; the others are put at a few places from 0.3 to 2.3."""

    def __init__(self, p, known=None):
        from .sample import values
        self.p, self.rng, self.known = p, random.Random(13), known or {}
        self.letters = {q.name: q for q in p.letters}
        d = p.data
        self.var = {q.name: q for q in [d.get('x'), d.get('s'), d.get('t')] if isinstance(q, sp.Symbol)}
        self.own = {q.name for q in mentioned(d)} | set(self.letters)      # every letter of the problem, its variables too
        self.values = values

    def draw(self, names):
        mine = [self.letters[n] for n in names if n in self.letters]
        v = self.values(mine, self.p.conditions + self.p.assumed, self.rng, whole={q for q in mine if q.is_integer}) if mine else {}
        if v is None:
            return None
        out = {}
        for n in names:
            q = self.letters.get(n)
            if q is not None and q in v:
                out[n] = v[q]
            elif n in self.var and any(n in str(c) for c in self.p.conditions + self.p.assumed):
                w = self.values([self.var[n]], self.p.conditions + self.p.assumed, self.rng)
                out[n] = w[self.var[n]] if w else sp.Rational(self.rng.randint(30, 230), 100)
            elif n in ('n', 'm', 'j') or n == 'k' and n not in self.var:
                out[n] = sp.Integer(self.rng.randint(1, 6))       # a counter: a whole number, as cos(pi n) = (-1)^n needs
            else:
                out[n] = sp.Rational(self.rng.randint(30, 230), 100)
        return out


def named(t, known):
    """F(k), f(x) and the like written out, for the functions the problem gives: known = {(name, variable): LaTeX}."""
    for (f, v), tex in known.items():
        t = re.sub(r'(?<![\\A-Za-z])%s\s*(\\left\(\s*%s\s*\\right\)|\(\s*%s\s*\))' % (f, v, v), lambda m: '\\left(%s\\right)' % tex, t)
    return t


def statement(t, places):
    """Verdict and reason for one formula."""
    t = named(t, places.known)
    if re.search(r'\\(le|ge|leq|geq|ne|neq|to|approx|sim|in|subset|lt|gt)\b|<|>', t):
        raise Unread('not an equation')
    sides = split_top(t)
    if len(sides) < 2:
        return None
    if any(bare(q) for q in sides):
        raise Unread('it names a value')
    if any(re.search(r'(?<![A-Za-z\\])C(?![A-Za-z])', q) for q in sides):
        raise Unread('a constant of integration')
    if any(re.search(r'(?<![A-Za-z\\])d\s*[A-Za-z](?![A-Za-z])', integrals(q)[0]) for q in sides):
        raise Unread('a differential')
    S = [side(q) for q in sides]
    names = sorted({q.name for s in S for q in symbols_of(s)})
    agree = differ = 0
    for _ in range(5):
        at0 = places.draw(names)
        if at0 is None:
            break
        at = {}
        for s in S:
            for q in symbols_of(s):
                if q.name in at0:
                    at[q] = at0[q.name]
        try:
            with limit(3):
                vals = [value(s, at) for s in S]
        except (TimeUp, ZeroDivisionError, ValueError, TypeError, OverflowError, ArithmeticError):
            continue
        except Exception:
            continue
        size = max(abs(z) for z in vals)
        if all(abs(z - vals[0]) <= 1e-9 * (1 + size) for z in vals[1:]):
            agree += 1
        else:
            differ += 1
    if agree >= 2 and differ == 0:
        return 'right', ''
    own = places.own | set(places.var)
    from .tangents import NOUN as CURVE_EQUATIONS
    if places.p.type == 'vector' and places.p.data.get('op') in CURVE_EQUATIONS:
        raise Unread('%d places agree and %d differ; an equation of a line, plane or circle holds only on it' % (agree, differ))
    meant = not names or (places.p.type in IDENTITIES and set(names) <= own) or \
        (not set(names) & own and all(n.islower() and len(n) == 1 for n in names))       # only letters the steps bring in, not unknowns A, B
    if differ >= 3 and agree == 0 and meant:
        return 'wrong', 'the sides differ at %d places' % differ
    raise Unread('%d places agree and %d differ' % (agree, differ))


def known_of(p, answer):
    """The functions a problem gives, as LaTeX: f and F of a transform."""
    from .fns import to_sympy
    d = p.data
    if p.type == 'transform' and answer:
        return {('f', d['x'].name): sp.latex(to_sympy(d['f0'])), ('F', d['s'].name): answer}
    if p.type == 'ilaplace' and answer:
        return {('F', d['s'].name): sp.latex(to_sympy(d['F'])), ('f', d['t'].name): answer}
    return {}


def check(p, worked, answer=None):
    """[(verdict, step text, reason)] for the statements of the steps; answer is the LaTeX of the checked answer."""
    known = known_of(p, answer)
    places = Places(p, known)
    out = []

    def walk(ns, top):
        for n in ns:
            places.known = known if top else {}          # nested steps may use F for another transform (G of a shifted g)
            for f in maths(n['t']):
                if '=' not in f:
                    continue
                try:
                    r = statement(f, places)
                    if r:
                        out.append((r[0], n['t'], r[1] if r[1] else f))
                except Unread as e:
                    out.append(('unread', n['t'], '%s: %s' % (f[:60], e)))
                except Exception as e:
                    out.append(('unread', n['t'], '%s: %s' % (type(e).__name__, e)))
            walk(n.get('s') or [], False)
    walk(worked or [], True)
    return out

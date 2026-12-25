r"""Read LaTeX maths into SymPy. Anything not understood raises Bad: the reader never guesses silently.

Printed maths is sometimes ambiguous: \cos(n+1)x means cos((n+1)x), but \cos(ax)b means b cos(ax).
`absorb` chooses the reading; the library tries each reading and lets the numbers decide.
"""
import re

import sympy as sp

from . import fns as F


class Bad(Exception):
    pass


TOKEN = re.compile(r'\\(?:mathrm|mathit|mathbf|boldsymbol|operatorname|mathfrak|text)\{[^{}]*\}|\\[A-Za-z]+|\\[{}|]'
                   r'|\d+(?:\.\d+)?|[A-Za-z]|\S')
NOISE = [(re.compile(r'\\(?:left|right)\s*\.'), ' '),
         (re.compile(r'\\rule\[[^\]]*\]\{[^}]*\}\{[^}]*\}'), ' '),
         (re.compile(r'\\(?:[bB]igg?[lrm]?|left|right|displaystyle|textstyle|limits|quad|qquad)(?![A-Za-z])|\\hspace\{[^}]*\}|\\[,;!: ]|~'), ' '),
         (re.compile(r'\\[dtc]?frac(?![A-Za-z])'), r'\\frac'),
         (re.compile(r'\\(?:lvert|rvert|vert|mid)(?![A-Za-z])'), '|'),
         (re.compile(r'\\(?:cdot|times|ast)(?![A-Za-z])'), r'\\cdot '),
         (re.compile(r'\\mathrm\{([eidπ])\}(?!\s*_)'), lambda m: r'\mathrm{d}' if m[1] == 'd' else m[1]),
         (re.compile(r'\\[dt]binom(?![A-Za-z])'), r'\\binom'),
         (re.compile(r'\\genfrac\s*\{\}\{\}\{0pt\}\{\d?\}'), r'\\binom'),
         (re.compile(r'\{\}_\{?(\d)\}?F_\{?(\d)\}?'), r'\\mathit{HYP\1\2}')]
V = sp.Symbol
arccot = lambda z: sp.pi / 2 - sp.atan(z)
ELEM = {'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan, 'cot': sp.cot, 'sec': sp.sec, 'csc': sp.csc, 'cosec': sp.csc,
        'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh, 'coth': sp.coth, 'sech': sp.sech, 'cosech': sp.csch,
        'csch': sp.csch, 'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan, 'arccot': arccot,
        'arcsinh': sp.asinh, 'arccosh': sp.acosh, 'arctanh': sp.atanh, 'arccoth': sp.acoth, 'arccosec': sp.acsc,
        'ln': sp.log, 'log': sp.log, 'exp': sp.exp, 'min': sp.Min, 'max': sp.Max, 'Re': lambda z: z, 'Im': sp.im, 'arg': sp.arg, 'sign': sp.sign}
NAMED = {'Ei': sp.Ei, 'ci': sp.Ci, 'Ci': sp.Ci, 'li': sp.li, 'si': lambda z: sp.Si(z) - sp.pi / 2, 'Si': sp.Si,
         'shi': sp.Shi, 'Shi': sp.Shi, 'chi': sp.Chi, 'Chi': sp.Chi, 'erf': sp.erf, 'erfc': sp.erfc, 'erfi': sp.erfi,
         'min': sp.Min, 'max': sp.Max, 'sign': sp.sign}
ORDER = {'J': sp.besselj, 'Y': sp.bessely, 'N': sp.bessely, 'I': sp.besseli, 'K': sp.besselk, 'H': sp.hermite,
         'T': sp.chebyshevt, 'U': sp.chebyshevu, 'D': F.ParD}
BOLD = {'H': F.StruveH, 'L': F.StruveL, 'J': F.AngerJ, 'E': F.WeberE}
KELVIN = {'ber': F.KelvBer, 'bei': F.KelvBei, 'ker': F.KelvKer, 'kei': F.KelvKei}
GREEK = set('alpha beta gamma delta epsilon varepsilon eta theta vartheta kappa lambda mu nu xi rho varrho sigma tau '
            'phi varphi chi omega upsilon ell zeta psi Phi Psi Delta Omega Lambda Theta'.split())
REL = {'<': sp.Lt, '>': sp.Gt, '\\le': sp.Le, '\\leq': sp.Le, '\\ge': sp.Ge, '\\geq': sp.Ge, '\\ne': sp.Ne,
       '\\neq': sp.Ne, '=': sp.Eq}
STOP = {'', '+', '-', '=', '}', ')', ']', ',', ';', '<', '>', '&', '\\}', ':', '.', '\\le', '\\ge', '\\leq', '\\geq',
        '\\ne', '\\neq', '\\pm', '\\mp', '\\to', '\\equiv', '\\approx', '\\rfloor'}


def power(b, p):
    """b**p, refusing numbers too large to write out."""
    if b.is_number and p.is_number and b not in (0, 1, -1, sp.E) and (not p.is_finite or abs(p) > 2000):
        raise Bad('a power that is too large')
    return b**p


def factorial(n):
    if n.is_number and n > 2000:
        raise Bad('a factorial that is too large')
    return sp.factorial(n)


def clean(t):
    for pat, rep in NOISE:
        t = pat.sub(rep, t)
    return t


class Reader:
    def __init__(self, t, var=None, absorb='var', betafn=False):
        self.t = TOKEN.findall(clean(t))
        self.i, self.bars, self.var, self.absorb, self.betafn, self.dv = 0, 0, var, absorb, betafn, None
        self.bound = []

    # --- tokens
    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ''

    def next(self):
        c = self.peek()
        self.i += 1
        return c

    def eat(self, c):
        g = self.next()
        if g != c:
            raise Bad('expected %s, found %s' % (c, g or 'the end'))

    @staticmethod
    def name(c):
        m = re.match(r'\\(mathrm|mathit|mathbf|boldsymbol|operatorname|mathfrak|text)\{([^{}]*)\}', c)
        return (m[1], m[2]) if m else (None, c[1:] if c.startswith('\\') and len(c) > 1 else c)

    def group(self):
        """A braced group or a single following character, as TeX reads it."""
        if self.peek() == '{':
            self.next()
            e = self.expr()
            self.eat('}')
            return e
        c = self.peek()
        if re.fullmatch(r'\d\d+', c):
            self.t[self.i] = c[1:]
            return sp.Integer(c[0])
        if c == '-':
            self.next()
            return -self.group()
        return self.atom()

    # --- sums and products
    def expr(self):
        sign = 1
        if self.peek() in ('+', '-'):
            sign = -1 if self.next() == '-' else 1
        e = sign * self.term()
        while self.peek() in ('+', '-'):
            e = e + self.term() if self.next() == '+' else e - self.term()
        return e

    def at_stop(self):
        c = self.peek()
        return c in STOP or (c == '|' and self.bars)

    def is_function(self):
        c = self.peek()
        k, n = self.name(c)
        return (n in ELEM and (k in (None, 'operatorname', 'mathrm'))) or k in ('operatorname', 'mathit', 'mathbf') \
            or (k == 'mathrm' and n == 'B') or (k == 'boldsymbol' and n in 'KE') \
            or c in ('\\Gamma', '\\int', '\\sum', '\\prod', '\\Phi', '\\zeta', '\\psi', '\\Psi', '\\Pi')

    def term(self, arg=False):
        """A product. With arg=True, only as much as a function without brackets takes."""
        e = None
        while not self.at_stop():
            c = self.peek()
            if c == '\\cdot':
                if arg and e is not None:
                    break
                self.next()
                continue
            if c == '/':
                if e is None:
                    raise Bad('nothing before /')
                self.next()
                e = e / self.factor()
                continue
            if arg and e is not None and (self.is_function() or c in ('(', '[', '\\{', '|', '\\mathrm{d}', '\\frac', '\\sqrt')
                                          or (c == 'e' and self.peek(1) == '^')):
                break
            f = self.factor()
            e = f if e is None else e * f
        if e is None:
            raise Bad('something is missing before %s' % (self.peek() or 'the end'))
        return e

    def factor(self):
        b = self.atom()
        while self.peek() in ('^', '!'):
            if self.next() == '!':
                if self.peek() == '!':
                    self.next()
                    b = F.DoubleFact(b)
                else:
                    b = factorial(b)
            else:
                if self.peek() == '{' and self.peek(1) == '\\circ' or self.peek() == '\\circ':
                    while self.next() not in ('\\circ',):
                        pass
                    if self.peek() == '}':
                        self.next()
                    b = b * sp.pi / 180
                    continue
                b = power(b, self.group())
        return b

    def args(self):
        """Arguments of a function, as a list of lists split at ; (and | or :)."""
        o = self.next()
        close = {'(': ')', '[': ']', '\\{': '\\}'}.get(o)
        if not close:
            raise Bad('a function needs brackets, found %s' % (o or 'the end'))
        bars, self.bars = self.bars, 0
        out = [[self.expr()]]
        while self.peek() in (',', ';', ':'):
            if self.next() == ',':
                out[-1].append(self.expr())
            else:
                out.append([self.expr()])
        self.eat(close)
        self.bars = bars
        return out

    def flat(self, n):
        a = [x for g in self.args() for x in g]
        if len(a) != n:
            raise Bad('wrong number of arguments')
        return a

    def power(self):
        if self.peek() == '^':
            self.next()
            return self.group()
        return None

    def applied(self, f, *a):
        """Handle J_n^2(x), where the power comes before the argument."""
        p = self.power()
        r = f(*a, *self.flat(1))
        return r if p is None else r**p

    # --- atoms
    def elementary(self, n):
        p = self.power()
        f = ELEM[n]
        if n in ('min', 'max'):
            return f(*[x for g in self.args() for x in g])
        if self.peek() in ('(', '[', '\\{'):
            j = self.i
            a = self.args()
            if len(a) != 1 or len(a[0]) != 1:
                raise Bad('one argument expected')
            a = a[0][0]
            if self.peek() in ('^', '!'):
                self.i = j
                a = self.factor()
            if self.takes_more(a):
                while self.peek() and not self.at_stop() and self.plain_factor():
                    a = a * self.factor()
                    if self.peek() == '/':
                        self.next()
                        a = a / self.factor()
        else:
            a = self.term(arg=True)
        if p == -1 and n in ('sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh'):
            return ELEM['arc' + n](a)
        r = f(a)
        return r if p is None else r**p

    def plain_factor(self):
        c = self.peek()
        k, n = self.name(c)
        return c == '\\pi' or (k is None and (len(c) == 1 and c.isalpha() and c not in 'e' or n in GREEK)) \
            or (c == '\\frac' and '\\pi' in self.t[self.i:self.i + 5])

    def takes_more(self, a):
        if self.absorb == 'none' or not self.plain_factor():
            return False
        if self.absorb == 'all':
            return True
        c = self.peek()
        if c == '\\pi' or c == '\\frac':
            return True
        return self.var is not None and self.name(c)[1] == self.var and not a.has(V(self.var))

    def atom(self):
        c = self.next()
        k, n = self.name(c)
        if re.fullmatch(r'\d+(\.\d+)?', c):
            return sp.Rational(c)
        if c in ('(', '[', '{', '\\{'):
            bars, self.bars = self.bars, 0
            e = self.expr()
            self.eat({'(': ')', '[': ']', '{': '}', '\\{': '\\}'}[c])
            self.bars = bars
            return e
        if c == '|':
            self.bars += 1
            e = self.expr()
            self.eat('|')
            self.bars -= 1
            return sp.Abs(e)
        if c == '\\lfloor':
            e = self.expr()
            self.eat('\\rfloor')
            return sp.floor(e)
        if c == '\\frac':
            a = self.group()
            return a / self.group()
        if c == '\\sqrt':
            if self.peek() == '[':
                self.next()
                r = self.expr()
                self.eat(']')
                return self.group()**(1 / r)
            return sp.sqrt(self.group())
        if c == '\\binom':
            a = self.group()
            return sp.binomial(a, self.group())
        if c == '\\mathrm{d}':
            v = self.next()
            if not v or not re.fullmatch(r'\\?[A-Za-z]+', v):
                raise Bad('d must be followed by a variable')
            self.dv = v.lstrip('\\')
            return V('DD')
        if c in ('\\sum', '\\prod'):
            return self.total(c)
        if c == '\\pi':
            return sp.pi
        if c == '\\infty':
            return sp.oo
        if c == 'e':
            return sp.E
        if c == 'i' and 'i' not in self.bound:
            return sp.I
        if c == '\\boldsymbol{C}':
            return sp.EulerGamma
        if c == '\\boldsymbol{G}':
            return sp.Catalan
        if n in ELEM and k in (None, 'operatorname', 'mathrm') and (len(n) > 1):
            return self.elementary(n)
        special = self.special(c, k, n)
        if special is not None:
            return special
        if c == '\\overline' and self.peek() == '{' and self.peek(1) == '\\operatorname{Ei}':
            self.next(), self.next(), self.eat('}')
            return self.applied(sp.Ei)
        if k is None and (len(c) == 1 and c.isalpha() or n in GREEK):
            return self.letter(c, n)
        raise Bad('unknown symbol %s' % c)

    def letter(self, c, n):
        s = n
        if self.peek() == '_':
            self.next()
            s = '%s_%s' % (n, self.group())
            if n in ('B', 'E') and self.peek() == '(':
                i = self.last_index(s)
                return (F.BernP if n == 'B' else F.EulerP)(i, *self.flat(1))
            if n == 'B' and self.peek() != '(':
                return F.Bern(sp.sympify(0) + self.last_index(s))
            if n == 'E' and self.peek() != '(':
                return F.Euler(self.last_index(s))
            if c.isupper() and self.peek() in ('(', '['):
                if c in 'JYIKPTUD':
                    return self.indexed(c, [self.last_index(s)])
                raise Bad('unmarked function %s' % n)
        if self.peek() == "'":
            self.next()
            if n == 'k' and s == 'k' and self.peek() != "'":
                return sp.sqrt(1 - V('k')**2)
            raise Bad('a prime (derivative)')
        if n == 'beta' and self.betafn and self.peek() == '(':
            return F.BetaF(*self.flat(1))
        if c in ('f', 'F', 'G', 'g', 'Q', 'R') and self.peek() == '(' and s == n:
            raise Bad('abstract function %s' % n)
        return V(s)

    def last_index(self, s):
        j = self.i - 1           # re-read the subscript as an expression
        if self.t[j] != '}':
            return Reader(self.t[j]).whole()
        d, b = 0, j
        while True:
            d += {'}': 1, '{': -1}.get(self.t[b], 0)
            if d == 0:
                break
            b -= 1
        return Reader(' '.join(self.t[b + 1:j])).whole()

    def total(self, c):
        self.eat('_')
        self.eat('{')
        v = self.next().lstrip('\\')
        if not re.fullmatch('[A-Za-z]+', v):
            raise Bad('sum index')
        self.eat('=')
        a = self.expr()
        self.eat('}')
        self.eat('^')
        self.bound.append(v)
        b = self.group()
        f = self.term()
        self.bound.remove(v)
        if f.has(V('DD')):
            raise Bad('a sum that contains the differential')
        return (sp.Sum if c == '\\sum' else sp.Product)(f, (V(v), a, b))

    def special(self, c, k, n):
        if c == '\\Gamma':
            p = self.power()
            a = [x for g in self.args() for x in g]
            if len(a) > 2:
                raise Bad('arguments of Gamma')
            r = sp.gamma(*a) if len(a) == 1 else sp.uppergamma(*a)
            return r if p is None else r**p
        if c == '\\gamma' and self.peek() == '(' and self.comma_inside():
            return sp.lowergamma(*self.flat(2))
        if c == '\\zeta' and self.peek() in ('(', '['):
            a = [x for g in self.args() for x in g]
            return sp.zeta(*a)
        if c == '\\psi' and self.peek() in ('(', '[', "'", '^'):
            m = 0
            while self.peek() == "'":
                self.next()
                m += 1
            if self.peek() == '^':
                self.next()
                self.eat('{')
                self.eat('(')
                m = self.expr()
                self.eat(')')
                self.eat('}')
            return sp.polygamma(m, *self.flat(1))
        if c == '\\Phi' and self.peek() in ('(', '[', '^'):
            p = self.power()
            a = self.args()
            r = sp.erf(*a[0]) if len(a) == 1 and len(a[0]) == 1 else F.Hyp11(a[0][0], a[0][1], a[1][0]) \
                if [len(g) for g in a] == [2, 1] else sp.lerchphi(*a[0]) if [len(g) for g in a] == [3] else None
            if r is None:
                raise Bad('arguments of Phi')
            return r if p is None else r**p
        if c == '\\Psi' and self.peek() in ('(', '['):
            return F.HypU(*self.flat(3))
        if c == '\\Pi' and self.peek() in ('(', '['):
            return F.EllPi(*self.flat(3))
        if c == '\\mathrm{B}' and self.peek() in ('(', '[', '_'):
            if self.peek() == '_':
                self.next()
                return F.BetaInc(self.group(), *self.flat(2))
            return sp.beta(*self.flat(2))
        if k == 'boldsymbol' and n in ('K', 'E') and self.peek() in ('(', '[', '^'):
            return self.applied(lambda m: (sp.elliptic_k if n == 'K' else sp.elliptic_e)(m**2))
        if k == 'operatorname':
            if n in KELVIN:
                v = sp.Integer(0)
                if self.peek() == '_':
                    self.next()
                    v = self.group()
                return self.applied(KELVIN[n], v)
            if n in NAMED:
                p = self.power()
                if self.peek() in ('(', '[', '\\{'):
                    a = [x for g in self.args() for x in g]
                else:
                    a = [self.term(arg=True)]
                r = NAMED[n](*a)
                return r if p is None else r**p
            raise Bad('unknown function %s' % n)
        if c == '{' or k is None:
            return None
        if k in ('mathbf', 'mathit', 'mathfrak') and self.peek() == '_':
            self.next()
            v = self.indices()
            if k == 'mathbf' and n in BOLD and len(v) == 1:
                return self.applied(BOLD[n], v[0])
            if k != 'mathit':
                raise Bad('unknown function %s' % n)
            return self.indexed(n, v)
        if k == 'mathit' and n.startswith('HYP'):
            p, q = int(n[3]), int(n[4])
            a = self.args()
            f = [x for g in a for x in g]
            if len(f) != p + q + 1 or len(a) != 3:
                raise Bad('arguments of pFq')
            return F.Hyp21(*f) if (p, q) == (2, 1) else F.Hyp11(*f) if (p, q) == (1, 1) else F.HypPFQ(p, q, *f)
        if k == 'mathit' and self.peek() in ('(', '[', '\\{', '^'):
            if n in ('S', 'C', 'L'):
                return self.applied({'S': F.FresS, 'C': F.FresC, 'L': F.Lobach}[n])
            p = self.power()
            a = self.args()
            f = [x for g in a for x in g]
            if n == 'F' and len(a) == 1 and len(f) == 2:
                r = sp.elliptic_f(f[0], f[1]**2)
            elif n == 'E' and len(a) == 1 and len(f) == 2:
                r = sp.elliptic_e(f[0], f[1]**2)
            elif n == 'F' and len(f) == 4:
                r = F.Hyp21(*f)
            else:
                raise Bad('arguments of %s' % n)
            return r if p is None else r**p
        return None

    def indices(self):
        if self.peek() != '{':
            return [self.group()]
        self.next()
        v = [self.expr()]
        while self.peek() == ',':
            self.next()
            v.append(self.expr())
        self.eat('}')
        return v

    def indexed(self, n, v):
        if n in ('M', 'W') and len(v) == 2:
            return self.applied(F.WhitM if n == 'M' else F.WhitW, *v)
        if n in ('s', 'S') and len(v) == 2:
            return self.applied(F.LommelS1 if n == 's' else F.LommelS2, *v)
        if len(v) != 1:
            raise Bad('indices of %s' % n)
        v = v[0]
        up = None
        if self.peek() == '^':
            self.next()
            if self.peek() == '{' and self.peek(1) == '(':           # H^{(1)}, P^{(a,b)}
                self.next()
                a = [x for g in self.args() for x in g]
                self.eat('}')
                if n == 'H' and a in ([1], [2]):
                    return self.applied(sp.hankel1 if a == [1] else sp.hankel2, v)
                if n == 'P' and len(a) == 2:
                    return self.applied(lambda z: F.JacP(v, a[0], a[1], z))
                raise Bad('upper index of %s' % n)
            up = self.group()
        if n in ('P', 'Q', 'L', 'C'):
            z = self.flat(1)[0]
            if n == 'C':
                if up is None:
                    raise Bad('C without upper index')
                return F.Gegen(v, up, z)
            if n == 'L':
                return F.Lague(v, up or 0, z)
            if n == 'P' and up is None:
                return sp.legendre(v, z) if v.is_Integer else F.LegP(v, 0, z)
            return (F.LegP if n == 'P' else F.LegQ)(v, up or 0, z)
        if n not in ORDER or (up is not None and n in 'THUD' and up != 2):
            raise Bad('unknown function %s' % n)
        z = self.flat(1)[0]
        r = ORDER[n](v, z)
        return r if up is None else r**up

    def comma_inside(self):
        d = 0
        for t in self.t[self.i:]:
            d += (t in '([{') - (t in ')]}')
            if t == ',' and d == 1:
                return True
            if d == 0:
                return False
        return False

    def whole(self):
        e = self.expr()
        while self.peek() in ('.', ',', ';'):
            self.next()
        if self.peek():
            raise Bad('cannot read from %s' % ' '.join(self.t[self.i:self.i + 4]))
        return e


def read(t, **kw):
    e = Reader(t, **kw).whole()
    if e.has(sp.nan, sp.zoo):
        raise Bad('undefined value')
    return e


def split_top(t, seps=('=',)):
    """Split at top-level separators, ignoring those inside brackets."""
    out, cur, depth = [], '', 0
    for m in re.finditer(r'\\[A-Za-z]+|\\.|.', t, re.S):
        c = m[0]
        depth += (c in '{([') - (c in '})]')
        if c in seps and depth <= 0:
            out.append(cur)
            cur = ''
        else:
            cur += c
    return out + [cur]


def integral(t, absorb='var', betafn=False):
    r"""\int_a^b ... dx -> (integrand, variable, lower, upper, factor in front)."""
    t = clean(t)
    m = re.search(r'\\int(?![A-Za-z])', t)
    if not m:
        raise Bad('no integral sign')
    if t.count('\\int') - t.count('\\intop') > 1 or '\\oint' in t or '\\iint' in t:
        raise Bad('more than one integral')
    front = t[:m.start()].strip()
    c = sp.Integer(1)
    if front:
        c = -1 if front == '-' else read(front, absorb=absorb)
    v = re.search(r'\\mathrm\{d\}\s*\\?([A-Za-z]+)', t) or re.search(r'(?<![A-Za-z\\])d\s*(\\?[A-Za-z]+)(?=\s*[}$.,]|\s*$)', t)
    if not v:
        raise Bad('no dx')
    var = v[1].lstrip('\\')
    var = var if var in GREEK else var[0]
    if '\\mathrm{d}' not in t:
        t = t[:v.start()] + '\\mathrm{d}' + v[1] + t[v.end():]
    R = Reader(t[re.search(r'\\int(?![A-Za-z])', t).end():], var=var, absorb=absorb, betafn=betafn)
    a = b = None
    for _ in range(2):
        if R.peek() == '_':
            R.next()
            a = R.group()
        elif R.peek() == '^':
            R.next()
            b = R.group()
    if (a is None) != (b is None):
        raise Bad('only one limit')
    f = R.expr() if '\\mathrm{d}' in R.t and R.t.index('\\mathrm{d}') >= len(R.t) - 2 else R.term()
    if R.peek() in ('.', ',') and R.i == len(R.t) - 1:
        R.next()
    if R.peek():
        raise Bad('cannot read from %s' % ' '.join(R.t[R.i:R.i + 4]))
    D = V('DD')
    if R.dv != var:
        raise Bad('no dx')
    g = sp.diff(f, D) if f.has(D) else None
    if g is None or g.has(D) or f.subs(D, 0) != 0:
        # "\int f + g dx": the sum is read whole, with dx on its last term only
        if g is not None and not g.has(D) and f.is_Add:
            g = f.subs(D, 1)
        else:
            raise Bad('dx in an unexpected place')
    return g, V(var), a, b, c


def conditions(t, names=None):
    """Read '[a>0, b>0]' into relations. The second value says whether all of it was understood."""
    t = clean(t).strip()
    out, full = [], True
    for piece in re.findall(r'\[((?:[^\[\]]|\[[^\[\]]*\])*)\]', t) or ([t] if t else []):
        parts = split_top(piece, (',', ';'))
        i = 0
        while i < len(parts):
            p = parts[i].strip()
            i += 1
            if not p or re.fullmatch(r'[.\s…]+', p) or re.fullmatch(r'\d+|[.\s]*', p):
                continue
            if 'integer' in p or 'natural' in p:
                continue
            try:
                out += relation(p)
                follow = parts[i].strip() if i < len(parts) else ''
                if re.search(r'=\s*\d+$', p) and re.fullmatch(r'\d+|\.+', follow):       # n = 1, 2, ...
                    e = out.pop()
                    out.append(sp.Ge(e.lhs, e.rhs))
            except Exception:
                full = False
    return out, full


def relation(p):
    q = re.split(r'(<|>|=|\\leq?(?![a-z])|\\geq?(?![a-z])|\\neq?(?![a-z]))', p)
    if len(q) < 3:
        raise Bad('not a relation')
    es = [read(x) for x in q[::2]]
    r = []
    for i, s in enumerate(q[1::2]):
        c = REL[s](es[i], es[i + 1], evaluate=False)
        r.append(c)
    return r

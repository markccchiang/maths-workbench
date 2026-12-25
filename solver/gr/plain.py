"""Read plain typed maths such as  exp(-a*x^2)*cos(2x)/sqrt(x). Nothing is ever run as code."""
import re

import sympy as sp

from . import fns as F
from .latex import Bad, factorial, power

TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d*)?|\.\d+)|(hyp[12]f1|[A-Za-zα-ωΑ-Ω]+(?:_\{?\w+\}?)?\d*)|(\*\*|<=|>=|!=|!!|[-+*/^()\[\]{},;|!=<>√∞π·×−∫]))')
half = lambda f: f
FUN = {n: getattr(sp, n) for n in 'sin cos tan cot sec csc sinh cosh tanh coth sech csch asin acos atan acot asinh acosh '
                                  'atanh acoth exp gamma erf erfc erfi floor zeta besselj bessely besseli besselk'.split()}
FUN.update({
    'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan, 'arccot': lambda z: sp.pi / 2 - sp.atan(z),
    'arcsinh': sp.asinh, 'arccosh': sp.acosh, 'arctanh': sp.atanh, 'arsinh': sp.asinh, 'arcosh': sp.acosh,
    'artanh': sp.atanh, 'cosec': sp.csc, 'cosech': sp.csch, 'tg': sp.tan, 'sh': sp.sinh, 'ch': sp.cosh, 'th': sp.tanh,
    'ln': sp.log, 'log': sp.log, 'log10': lambda z: sp.log(z) / sp.log(10), 'log2': lambda z: sp.log(z) / sp.log(2),
    'sqrt': sp.sqrt, 'cbrt': lambda z: z**sp.Rational(1, 3), 'abs': sp.Abs, 'sign': sp.sign, 'heaviside': sp.Heaviside, 'Heaviside': sp.Heaviside, 'sgn': sp.sign,
    'Gamma': lambda *a: sp.gamma(*a) if len(a) == 1 else sp.uppergamma(*a), 'Beta': sp.beta, 'beta': sp.beta,
    'psi': sp.digamma, 'digamma': sp.digamma, 'polygamma': sp.polygamma, 'zeta': sp.zeta, 'Zeta': sp.zeta,
    'J': sp.besselj, 'Y': sp.bessely, 'I': sp.besseli, 'K': sp.besselk, 'Ei': sp.Ei, 'Si': sp.Si, 'Ci': sp.Ci,
    'si': lambda z: sp.Si(z) - sp.pi / 2, 'ci': sp.Ci, 'li': sp.li, 'Shi': sp.Shi, 'Chi': sp.Chi,
    'polylog': sp.polylog, 'Li': sp.polylog, 'factorial': factorial, 'binomial': sp.binomial, 'min': sp.Min,
    'rf': sp.rf, 'pochhammer': sp.rf, 'Pochhammer': sp.rf,                 # the rising factorial a(a+1)...(a+n-1)
    'max': sp.Max, 'legendre': sp.legendre, 'P': sp.legendre, 'hermite': sp.hermite,
    'H': lambda n, *z: sp.hermite(n, *z) if z else sp.harmonic(n), 'harmonic': sp.harmonic,
    'laguerre': lambda n, *a: F.Lague(n, *(a if len(a) == 2 else (0, a[0]))), 'L': lambda n, z: F.Lague(n, 0, z),
    'chebyshevt': sp.chebyshevt, 'chebyshevu': sp.chebyshevu, 'T': sp.chebyshevt, 'U': sp.chebyshevu,
    'gegenbauer': F.Gegen, 'ellipk': lambda k: sp.elliptic_k(k**2), 'ellipe': lambda k: sp.elliptic_e(k**2),
    'hyp2f1': F.Hyp21, 'hyp1f1': F.Hyp11, 'struveh': F.StruveH, 'struvel': F.StruveL, 'whitw': F.WhitW,
    'whitm': F.WhitM, 'pcfd': F.ParD, 'hyperu': F.HypU, 'loggamma': sp.loggamma, 'airyai': sp.airyai,
})
ONLY_WITH_BRACKET = set('JYIKPHLTU')                       # single letters are functions only as J(0, x)
GREEK = dict(zip('αβγδεζηθικλμνξρστυφχψω', 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi rho '
                 'sigma tau upsilon phi chi psi omega'.split()))
GREEK_NAMES = set(GREEK.values()) | {'varphi', 'varepsilon'}
CONST = {'pi': sp.pi, 'Pi': sp.pi, 'PI': sp.pi, 'π': sp.pi, 'oo': sp.oo, 'inf': sp.oo, 'infinity': sp.oo, 'Infinity': sp.oo, 'e': sp.E, 'E': sp.E,
         'i': sp.I, 'EulerGamma': sp.EulerGamma, 'Catalan': sp.Catalan}


SUP = dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ˣʸⁿᵗᵃᵏ', '0123456789-+xynta'), **{'ᵏ': 'k'})


def tokens(t):
    out, i = [], 0
    t = t.replace('−', '-').replace('·', '*').replace('×', '*').rstrip()
    t = re.sub('[%s]+' % ''.join(SUP), lambda m: '^(%s)' % ''.join(SUP[c] for c in m[0]), t)   # x³, eˣ, e⁻ˣ as copied from a page
    while i < len(t):
        m = TOKEN.match(t, i)
        if not m or m.end() == i:
            raise Bad('cannot read %r' % t[i:i + 12].strip())
        out.append(('num', m[1]) if m[1] else ('id', m[2]) if m[2] else ('op', m[3]))
        i = m.end()
    return out


DIVISORS = []          # everything divided by since the list was last emptied: (x-1)/(x-1) becomes 1 at once, but has no value at 1


def divisors(xs, kept):
    """The divisors read so far that hold one of xs and no longer show in the expressions kept."""
    still = {t.base for e in kept for t in sp.sympify(e).atoms(sp.Pow) if t.exp.could_extract_minus_sign()}
    out = []
    for q in map(given, DIVISORS):
        for g in [f.base if f.is_Pow and f.exp.is_positive else f for f in sp.Mul.make_args(q)]:
            if g.has(*xs) and g not in still and -g not in still and g not in out:
                out.append(g)
    return out


class Reader:
    def __init__(self, toks, var=None):
        self.t, self.i, self.var = toks, 0, var

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ('end', '')

    def next(self):
        c = self.peek()
        self.i += 1
        return c

    def eat(self, s):
        c = self.next()
        if c[1] != s:
            raise Bad('expected %s, found %s' % (s, c[1] or 'the end'))

    def expr(self):
        s = 1
        while self.peek()[1] in ('+', '-'):
            s *= -1 if self.next()[1] == '-' else 1
        e = s * self.term()
        while self.peek()[1] in ('+', '-'):
            e = e + self.term() if self.next()[1] == '+' else e - self.term()
        return e

    def starts(self):
        k, v = self.peek()
        return k in ('num', 'id') or v in ('(', '[', '{', '√', '∞', 'π')

    def term(self):
        e = self.unary()
        while True:
            v = self.peek()[1]
            if v == '*':
                self.next()
                e = e * self.unary()
            elif v == '/':
                self.next()
                q = self.unary()
                DIVISORS.append(q)
                e = e / q
            elif self.starts():
                e = e * self.power()
            else:
                return e

    def unary(self):
        if self.peek()[1] == '-':
            self.next()
            return -self.unary()
        if self.peek()[1] == '+':
            self.next()
            return self.unary()
        return self.power()

    def power(self):
        b = self.atom()
        while self.peek()[1] in ('!', '!!'):
            b = factorial(b) if self.next()[1] == '!' else F.DoubleFact(b)
        if self.peek()[1] in ('^', '**'):
            self.next()
            return power(b, self.unary())
        return b

    def args(self):
        o = self.next()[1]
        close = {'(': ')', '[': ']', '{': '}'}[o]
        a = [self.expr()]
        while self.peek()[1] in (',', ';'):
            self.next()
            a.append(self.expr())
        self.eat(close)
        return a

    def atom(self):
        k, v = self.next()
        if k == 'num':
            return sp.Rational(v)
        if v in ('(', '[', '{'):
            self.i -= 1
            a = self.args()
            if len(a) != 1:
                raise Bad('unexpected comma')
            return a[0]
        if v == '|':
            e = self.expr()
            self.eat('|')
            return sp.Abs(e)
        if v == '√':
            return sp.sqrt(self.power())
        if v in ('∞', 'π'):
            return CONST['oo' if v == '∞' else 'pi']
        if k != 'id':
            raise Bad('something is missing before %s' % (v or 'the end'))
        return self.word(v)

    def word(self, v):
        v = ''.join(GREEK.get(c, c) for c in v).replace('{', '').replace('}', '')
        bracket = self.peek()[1] == '('
        if v in FUN and (bracket or (v not in ONLY_WITH_BRACKET and v not in GREEK_NAMES and self.peek()[1] in ('^', '**') and len(v) > 1)
                         or (len(v) > 1 and v not in GREEK_NAMES and self.starts())):
            p = None
            if self.peek()[1] in ('^', '**'):                              # sin^2(x)
                self.next()
                p = self.unary() if self.peek()[1] != '(' else self.atom()
            if self.peek()[1] == '(':
                a = self.args()
            else:                                                           # sin 2x
                a = [self.power()]
                while self.peek()[0] == 'num' or (self.peek()[0] == 'id' and self.peek()[1] not in FUN):
                    a[0] = a[0] * self.power()
            try:
                r = FUN[v](*a)
            except TypeError:
                raise Bad('wrong number of arguments for %s' % v)
            if p == -1 and 'a' + v in FUN:
                return FUN['a' + v](*a)
            return r if p is None else r**p
        if v in CONST:
            return CONST[v]
        if v in GREEK_NAMES or len(v) == 1 or re.fullmatch(r'[A-Za-z](_\w+|\d+)', v):
            if len(v) > 1 and v not in GREEK_NAMES and '_' not in v:
                v = v[0] + '_' + v[1:]
            return sp.Symbol(v)
        if bracket:
            raise Bad('unknown function %s' % v)
        if len(v) <= 4 and v.isalpha():                                     # "ax" means a*x
            r = sp.Integer(1)
            for i, c in enumerate(v):
                r = r * (CONST[c] if c in ('e', 'i') else sp.Symbol(c))
            if self.peek()[1] in ('^', '**'):
                self.next()
                last = sp.Symbol(v[-1])
                r = r / last * last**self.unary()
            return r
        raise Bad('unknown word %s' % v)


GIVEN = {}                         # letters with a value, as in  for a=b  (set by reader.read)


def given(e):
    return e.subs(GIVEN) if GIVEN else e


def read(t):
    R = Reader(tokens(t))
    e = R.expr()
    if R.peek()[0] != 'end':
        raise Bad('cannot read from %s' % ' '.join(v for _, v in R.t[R.i:R.i + 4]))
    return given(e)


def relations(t):
    """'a>0, n integer' -> relations and the letters declared whole."""
    out, whole = [], set()
    names = []                                          # a, b real  and  m, n integer
    for p in re.split(r',|;|\band\b', t):
        p = p.strip().replace('≤', '<=').replace('≥', '>=').replace('≠', '!=')
        if not p:
            continue
        m = re.fullmatch(r'(\w+)\s+(?:is\s+)?(?:an?\s+)?(?:integer|whole)s?(?:\s+numbers?)?', p)
        if m:
            whole |= {sp.Symbol(str(read(n))) for n in names + [m[1]] if sp.Symbol(n) not in GIVEN}
            names = []
            continue
        m = re.fullmatch(r'(\w+)\s+(?:is\s+|are\s+)?(?:an?\s+)?real(?:\s+numbers?)?', p)
        if m:
            out += [sp.Lt(-sp.oo, sp.Symbol(str(read(n))), evaluate=False) for n in names + [m[1]] if sp.Symbol(n) not in GIVEN]
            names = []
            continue
        if re.fullmatch(r'[A-Za-z]\w*', p):
            names.append(p)
            continue
        q = re.split(r'(<=|>=|!=|<|>|=)', p)
        if len(q) < 3:
            raise Bad('cannot read the condition %s' % p)
        E = [read(z) for z in q[::2]]
        for i, s in enumerate(q[1::2]):
            out.append({'<': sp.Lt, '>': sp.Gt, '<=': sp.Le, '>=': sp.Ge, '=': sp.Eq, '!=': sp.Ne}[s](E[i], E[i + 1], evaluate=False))
    if names:
        raise Bad('cannot read the condition %s' % names[0])
    return out, whole

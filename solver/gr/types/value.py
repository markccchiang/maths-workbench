"""A value: an expression with no letters, such as cos(pi) + sin(pi/2), 5! or gamma(1/2), typed bare or as value(...).

The answer is SymPy's exact value. The check works out the expression as typed, without SymPy's evaluation (read with evaluation
off, then calculated with mpmath to 30 digits), and compares it with the answer worked out the same way; the decimal is shown.
This kind is read last, after every other kind has declined the text.
"""
import re

import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, build
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, split_conditions

DPS = 30
DIGITS = 20                                         # shown, unless value(..., n) asks for n


def ones(e):
    """Without the factors 1 that reading with evaluation off leaves: 1*cos(1*pi) is cos(pi)."""
    def strip(u):
        args = [a for a in u.args if a != 1]
        return sp.Integer(1) if not args else args[0] if len(args) == 1 else sp.Mul(*args, evaluate=False)
    def negative(u):                                    # -4 is read as 4 (-1)
        rest = [a for a in u.args if a != -1]
        return -rest[0] if len(rest) == 1 and rest[0].is_Number else u
    with sp.evaluate(False):
        e = e.replace(lambda u: u.is_Mul and any(a == 1 for a in u.args), strip)
        return e.replace(lambda u: u.is_Mul and len(u.args) == 2 and sp.S.NegativeOne in u.args and all(a.is_Number for a in u.args), negative)


def read(t):
    """cos(pi), value(pi, 50), x^2 + 1 for x = 3, value(a*b, a=2, b=5)."""
    from .integral import _commas
    body, words = split_conditions(t)
    if words or is_latex(body):
        return None
    m = re.fullmatch(r'\s*(?:value|N|evaluate)\s*\((.*)\)\s*', body, re.S)
    P = _commas(m[1]) if m else [body]
    text, digits, mine = P[0], DIGITS, {}
    for q in P[1:]:
        g = re.fullmatch(r'\s*([A-Za-z]\w*)\s*=\s*(.+?)\s*', q)
        if g:
            mine[plain.read(g[1])] = plain.read(g[2])
        elif re.fullmatch(r'\s*\d+\s*', q) and 1 <= int(q) <= 1000:
            digits = int(q)
        else:
            raise Bad('please type value(expression), value(expression, digits) with up to 1000 digits, or value(expression, x=2)')
    if re.search(r'[=<>≤≥]', text):
        return None
    outer = plain.GIVEN
    given = {**outer, **mine}
    try:
        plain.GIVEN = given
        with limit(3):
            e = plain.read(text)
    except TimeUp:
        raise Bad('this takes too long to work out')
    except Bad:
        return None
    finally:
        plain.GIVEN = outer
    if e.free_symbols or e.atoms(AppliedUndef):
        if m:
            raise Bad('a value has no letters; give each a value, as in value(x^2, x=3), or type simplify(...)')
        return None
    if e.has(sp.nan, sp.zoo):
        raise Bad('this has no value')
    try:
        plain.GIVEN = given
        with sp.evaluate(False):
            typed = ones(plain.read(text))
        plain.GIVEN = {}
        with sp.evaluate(False):
            letters = ones(plain.read(text))
    except Exception:
        typed, letters = e, None
    finally:
        plain.GIVEN = outer
    used = {k: v for k, v in given.items() if letters is not None and k in letters.free_symbols}
    return Problem('value', t, dict(e=e, typed=typed, letters=letters if used else None, given=sorted(used.items(), key=lambda kv: str(kv[0])), digits=digits))


def show(p):
    return sp.latex(p.data['typed'], order='none', ln_notation=True)       # in the order typed: 2 - 5, not -5 + 2


def number(e, dps=DPS):
    """e worked out by mpmath, from the expression as it stands."""
    with mp.workdps(dps + 10):
        y = build(e)({})
        if isinstance(y, mp.mpc) and abs(y.imag) <= mp.mpf(10)**-(dps + 5) * max(abs(y.real), 1):
            y = y.real
        return +y


class Checker:
    """The answer must equal the expression as typed, both worked out by mpmath to 30 digits."""

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.done, self.trouble, self.divergent = [], [], 0
        self.y = None
        self.dps = max(DPS, p.data.get('digits', DIGITS) + 10)

    def prepare(self, n=3):
        if self.y is None:
            try:
                with limit(self.seconds):
                    self.y = number(self.p.data['typed'], self.dps)
            except (TimeUp, CannotEvaluate, ValueError, TypeError, ZeroDivisionError, OverflowError) as z:
                self.trouble.append(str(z) or type(z).__name__)
                self.y = False
        return [({}, self.y)] if self.y is not False else []

    def check(self, ans, quick=False):
        self.answer = ans.value
        self.prepare()
        if self.y is False:
            return Verdict('no', 'the expression could not be worked out numerically')
        try:
            with limit(6):
                r = number(ans.value, self.dps)
        except (TimeUp, CannotEvaluate, ValueError, TypeError, ZeroDivisionError, OverflowError):
            return Verdict('no', 'the answer could not be worked out numerically')
        if not mp.isfinite(self.y) or not mp.isfinite(r):
            return Verdict('no', 'no finite value')
        if abs(self.y - r) > mp.mpf(10)**-(self.dps - 4) * (1 + abs(self.y)):
            return Verdict('wrong', 'the numbers differ', [({}, self.y, r)])
        return Verdict('yes', '', [({}, self.y, r)])

    def confirm(self, verdict, seconds=6):
        try:
            with limit(seconds):
                if sp.simplify(self.p.data['typed'] - self.answer) == 0:
                    verdict.level, verdict.second = 'twice', 'SymPy showing the difference is zero'
        except (TimeUp, Exception):
            pass
        return verdict


TYPE = register(ProblemType('value', read, show, Checker, ['sympy']))

"""Turn what the user typed, plain or LaTeX, into a Problem."""
import re

import sympy as sp

from . import latex, plain
from .latex import Bad
from .problem import TYPES

WITH = re.compile(r'(?:[,;]?\s*\\?(?:quad|qquad|text\{)?\s*)\b(?:for|where|when|with|assuming|if|given)\b(?:\s*\})?(.*)$', re.S)


def is_latex(t):
    return bool(re.search(r'\\[A-Za-z]|[_^]\{', t))


def read(text):
    """Problem from text, with or without a command such as solve(...)."""
    from .bare import command
    from .phrases import phrase
    t = text.strip().strip('$').strip()
    t = text = partial_sums(t)
    if t and len(t) <= 2000:
        said = phrase(t)                                   # asked in words: integral of ... from 0 to infinity
        if said is not None:
            p = read(said)
            p.text = said
            return p
    if t and len(t) <= 2000 and not has_command(t):
        try:
            whole = command(t)
        except Bad as e:
            bare = e
        else:
            bare = None
            if whole is not None:
                p = read_command(whole)
                p.text = whole
                return p
        try:
            return read_command(text)
        except Bad:
            if bare is not None:
                raise bare
            raise
    return read_command(text)


def partial_sums(t):
    """limit(sum(f, k, a, n), n, oo), the limit of the partial sums, is the series sum(f, k, a, oo)."""
    from .types.integral import _commas
    m = re.fullmatch(r'\s*limit\s*\(\s*sum\s*\((.*)\)\s*,\s*([A-Za-z]\w*)\s*,\s*(?:oo|inf|infinity)\s*\)\s*((?:for\b.*)?)', t, re.S)
    if m:
        P = _commas(m[1])
        if len(P) == 4 and P[3].strip() == m[2] and m[2] not in re.findall(r'[A-Za-z]\w*', P[0] + P[2]):
            return 'sum(%s, %s, %s, oo)%s' % (P[0], P[1].strip(), P[2].strip(), (' ' + m[3]) if m[3] else '')
    return t


def has_command(t):
    """int(...), det(...), ...: a word and one pair of brackets that closes at the very end. Not sin(x)*cos(x)=cos(x)."""
    body, depth = split_conditions(t)[0], 0
    if not re.match(r'[A-Za-z]{2,}\w*\s*\(', body):
        return False
    for i, c in enumerate(body):
        depth += (c == '(') - (c == ')')
        if c == ')' and not depth:
            return i == len(body.rstrip()) - 1
    return True


def read_command(text):
    """Problem from text. Raises Bad with a message meant for the user."""
    t = text.strip().strip('$').strip()
    if not t:
        raise Bad('nothing was typed')
    if len(t) > 2000:
        raise Bad('the input is too long')
    if '\\' not in t and t.count('(') != t.count(')'):
        raise Bad('a bracket is not closed' if t.count('(') > t.count(')') else 'there is one closing bracket too many')
    from .types import antiderivative, approx, converges, diffs, domain, domains, everyday, extrema, fourierseries, fouriervalue, inequality, integral, maps, matrix, monotone, multiple, ode, odes, powerseries, series2, shaded, plot, region, stepwise, sums, transform, vector, value  # noqa: F401  (registers the types; value last: it takes what no other kind reads)
    t0, (body, words) = t, split_conditions(t)
    fixed, rest = {}, []
    for c in re.split(r',|;|\band\b', words) if words and '\\' not in words else []:
        m = re.fullmatch(r'\s*([A-Za-z]\w*)\s*=\s*([^=<>]+?)\s*', c)
        if m and plain.read(m[1]).is_Symbol and plain.read(m[1]) not in fixed:
            fixed[plain.read(m[1])] = plain.read(m[2])
        else:
            rest.append(c)
    from .types.diffs import variable
    from .types.vector import own as own_vector
    own = variable(t0) + own_vector(t0)                      # diff(f, x, n) for x = p: the point of the derivative, not a value for x
    for s in [s for s in fixed if s.name in own]:
        rest.append('%s = %s' % (s, fixed.pop(s)))
    if fixed or own and rest:
        t = body + (' for ' + ','.join(rest) if rest else '')
        if any(s in v.free_symbols for s in fixed for v in fixed.values()):
            raise Bad('a letter in a condition such as a=b may not depend on itself')
    outer = plain.GIVEN                                      # a problem read inside another one keeps its values
    plain.GIVEN = {**outer, **fixed}
    try:
        for T in TYPES.values():
            p = T.read(t)
            if p is not None:
                p.text, p.fixed = t0, [sp.Eq(s, v, evaluate=False) for s, v in fixed.items()]
                return p
    finally:
        plain.GIVEN = outer
    raise Bad('this kind of problem is not known; try for example  int(exp(-a*x^2), x, 0, oo),  sum(1/k^2, k, 1, oo),  laplace(t^2, t, s)  or an equation such as  x^2=4')


def split_conditions(t):
    m = WITH.search(t)
    return (t[:m.start()].rstrip(' ,;'), m[1].strip()) if m else (t, '')


def settle(parts, conds, whole, var):
    """Give every letter its meaning: positive real unless the conditions say otherwise."""
    letters = sorted(set().union(*(p.free_symbols for p in parts)) - ({var} if var is not None else set()), key=str)
    new, assumed = {}, []
    for s in letters:
        mine = [c for c in conds if s in c.free_symbols]
        integer = s in whole or (latex_whole(s.name) and not any(c.free_symbols == {s} and isinstance(c, sp.Eq) for c in mine))
        free = any(_allows_negative(c, s) for c in mine)
        if free:
            new[s] = sp.Symbol(s.name, real=True, **({'integer': True} if integer else {}))
        else:
            new[s] = sp.Symbol(s.name, positive=True, **({'integer': True} if integer else {}))
            if not any(_says_positive(c, s) for c in mine):
                assumed.append(sp.Gt(new[s], 0, evaluate=False))
    return new, assumed, [new[s] for s in letters if new[s].is_integer]


def latex_whole(n):
    return bool(re.fullmatch('[mnkl]', n))


def _says_positive(c, s):
    return isinstance(c, (sp.Gt, sp.Ge)) and c.lhs == s and c.rhs.is_nonnegative or \
        isinstance(c, (sp.Lt, sp.Le)) and c.rhs == s and c.lhs.is_nonnegative


def _allows_negative(c, s):
    lo = {sp.Gt: 1, sp.Ge: 1, sp.StrictGreaterThan: 1, sp.StrictLessThan: -1}.get(type(c), 0)
    if c.free_symbols != {s}:
        return False
    if isinstance(c, (sp.Lt, sp.Le)) and c.lhs == s:
        return c.rhs.is_nonpositive or False
    if isinstance(c, (sp.Gt, sp.Ge)) and c.lhs == s:
        return bool(c.rhs.is_negative)
    if isinstance(c, (sp.Lt, sp.Le)) and c.rhs == s:
        return bool(c.lhs.is_extended_negative)
    try:
        if c.xreplace({s: -s}) == c:                    # |a| > 1, a^2 > 1, |a| < 1: the same for a and -a, so a may be negative
            return True
    except Exception:
        pass
    return c.has(sp.Abs) and lo == 0

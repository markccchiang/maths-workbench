"""The domain of a function:   domain(sqrt(x+1), x)   domain(log((2+x)/(2-x)), x)   domain(asin(x/2) + 1/x)

The domain is every real x where f(x) has a real value. It is solved as an inequality whose one relation is 'f is real'
(gr/inequality.py, the op 'real'): the points where that can change are where a part of f stops having a value (a root of
a negative number, the logarithm of 0, a division by 0, arcsin of more than 1), and one value between each two of them
decides. The steps list what each part needs, as x + 1 >= 0 for sqrt(x + 1), solve each with the steps of an inequality,
and put them together. The check is that of an inequality; the second one looks closely around every point where a part
stops having a value.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..inequality import Member, NotThisKind, Truth, counter, edges, number, solve, words, zeros
from ..latex import Bad
from ..problem import Answer, Problem, ProblemType, register
from ..reader import is_latex, settle, split_conditions
from ..roots import FAIL
from ..sample import values
from .integral import _commas, _conditions

USE = 'please type domain(f, x): every real x where f has a value, as in domain(sqrt(x+1), x)'
SAFE = (sp.sin, sp.cos, sp.exp, sp.Abs, sp.sinh, sp.cosh, sp.tanh, sp.atan, sp.asinh, sp.erf, sp.sign)


def read(t):
    body, words_ = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*domain\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[1])
    if len(P) not in (1, 2):
        raise Bad(USE)
    plain.DIVISORS.clear()
    f = plain.read(P[0])
    cs, whole = _conditions(words_)
    if len(P) == 2 and P[1].strip()[:1] in '[(':              # domain(f, [x, y]): in the plane or in space
        from .domains import make
        return make(f, [plain.read(q) for q in _commas(P[1].strip()[1:-1])], cs, whole, t, gone_of=lambda xs: plain.divisors(xs, [f]))
    if len(P) == 1 and len(f.free_symbols) > 1 and f.free_symbols <= set(sp.symbols('x y z')):
        from .domains import make
        xs = [v for v in sp.symbols('x y z') if v in f.free_symbols]
        return make(f, xs, cs, whole, t, gone_of=lambda xs: plain.divisors(xs, [f]))
    if len(P) == 2:
        x = plain.read(P[1])
        if not x.is_Symbol:
            raise Bad(USE)
    else:
        names = f.free_symbols - {c.lhs for c in cs if isinstance(c, sp.Eq)}
        if len(names) != 1:
            raise Bad('please say which letter is the variable, as in domain(sqrt(a - x), x)')
        x, = names
    gone = plain.divisors([x], [f])
    new, assumed, _ = settle([f] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f = f.xreplace(S)
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs if x not in c.free_symbols]
    letters = [new[k] for k in sorted(new, key=str)]
    p = Problem('inequality', t, dict(rels=[(f, 'real')], shown=[(f, 'real', sp.S.Reals)], x=X, gone=[g.xreplace(S) for g in gone], domain=f),
                letters, fix, assumed)
    if letters:
        v = values(letters, fix + assumed, random.Random(2), whole={s for s in letters if s.is_integer})
        if v is None:
            raise Bad('the conditions on the letters cannot be met')
        p.data['env'] = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
    return p


def show(p):
    from ..worked import L
    return r'\text{the domain of } f(%s) = %s' % (L(p.data['x']), L(p.data['domain']))


def needs(f, x, gone=()):
    """[(the part, what it needs)]: what = ('rels', [(g, op)], shown) or ('nonzero', g). None for a part not known here."""
    xs = list(x) if isinstance(x, (list, tuple)) else [x]       # domains in several variables too (domains.py)
    out = []
    for t in sp.preorder_traversal(f):
        if not t.has(*xs) or t in xs or t.is_Add or t.is_Mul or isinstance(t, SAFE):
            continue
        if t.is_Pow:
            b, e = t.as_base_exp()
            if not b.has(*xs) or (e.is_Integer and e > 0):
                continue
            if e.is_Integer:
                need = ('nonzero', b)
            elif e.has(*xs) or e.is_negative:
                need = ('rels', [(b, '>')], [(b, '>', 0)])
            elif e.is_Rational:
                need = ('rels', [(b, '>=')], [(b, '>=', 0)])
            else:
                return None
        elif isinstance(t, sp.log):
            g = t.args[0]
            need = ('rels', [(g, '>')], [(g, '>', 0)])
        elif isinstance(t, (sp.asin, sp.acos)):
            g = t.args[0]
            need = ('rels', [(g - 1, '<='), (g + 1, '>=')], [(-1, '<=', g), (g, '<=', 1)])
        elif isinstance(t, sp.acosh):
            g = t.args[0]
            need = ('rels', [(g - 1, '>=')], [(g, '>=', 1)])
        elif isinstance(t, sp.atanh):
            g = t.args[0]
            need = ('rels', [(g - 1, '<'), (g + 1, '>')], [(-1, '<', g), (g, '<', 1)])
        elif isinstance(t, (sp.tan, sp.sec)):
            need = ('nonzero', sp.cos(t.args[0]))
        elif isinstance(t, (sp.cot, sp.csc)):
            need = ('nonzero', sp.sin(t.args[0]))
        else:
            return None
        if not any(q[1] == need for q in out):
            out.append((t, need))
    for g in gone:                                       # x/x: the divisor that cancelled while it was read
        if not any(q[1] == ('nonzero', g) for q in out):
            out.append((None, ('nonzero', g)))
    return out


def steps(p, a):
    """What each part needs, each solved, and all of them together."""
    from ..inequality import TEX
    from ..worked import L, node
    from ..worked import worked as of
    d, x = p.data, p.data['x']
    if p.letters:
        return []
    try:
        with limit(30):
            N = needs(d['domain'], x, d['gone'])
            if N is None:
                return []
            if not N:
                if a.value != sp.S.Reals and a.value != sp.Interval(-sp.oo, sp.oo):
                    return []
                return [node('Every part of $%s$ has a value for every real $%s$, so the domain is every real number' % (L(d['domain']), L(x)))]
            rows, S, repeats = [], sp.S.Reals, False
            for part, need in N:
                if need[0] == 'rels':
                    rels, shown = need[1], need[2]
                    v = solve(rels, x)['value']
                    q = Problem('inequality', '', dict(rels=rels, shown=shown, x=x, gone=[]), [])
                    try:
                        sub = of(q, Answer(v, 'signs')) or []
                    except Exception:
                        sub = []
                    asked = ' \\text{ and } '.join('%s %s %s' % (L(l), TEX[op], L(r)) for l, op, r in shown) if len(shown) == 1 or shown[0][2] != shown[1][0] else \
                        '%s %s %s %s %s' % (L(shown[0][0]), TEX[shown[0][1]], L(shown[0][2]), TEX[shown[1][1]], L(shown[1][2]))
                    said = '' if words(v, x).replace(' ', '') == asked.replace(' ', '') else ': that is $%s$' % words(v, x) if v != sp.EmptySet else ': that is true for no real $%s$' % L(x)
                    rows.append(node('$%s$ needs $%s$%s' % (L(part), asked, said), sub))
                    if isinstance(v, sp.Tuple):
                        repeats = True
                    else:
                        S = S.intersect(v)
                else:
                    g = need[1]
                    Z = zeros(g, x)
                    n = next((c for z in Z for c in [counter(z, {x})] if c is not None), None)
                    said = ',\\ '.join(L(z) for z in Z)
                    if part is None:
                        text = 'As typed, the function divides by $%s$, which must not be $0$' % L(g)
                    elif part.is_Pow and part.exp.is_negative:
                        text = '$%s$: the divisor $%s$ must not be $0$' % (L(part), L(g))
                    else:
                        text = '$%s$ needs $%s \\ne 0$' % (L(part), L(g))
                    rows.append(node(text + (', so $%s \\ne %s$%s' % (L(x), said, ', where $%s$ is any whole number' % L(n) if n is not None else '') if Z else ', which holds for every real $%s$' % L(x))))
                    if n is not None:
                        repeats = True
                    else:
                        S = S - sp.FiniteSet(*Z)
            if not repeats and not same(S, a.value):
                return []
    except (TimeUp, NotThisKind, sp.PolynomialError, NotImplementedError, TypeError, ValueError) + FAIL:
        return []
    out = [node('The function has a real value where each of its parts has one', rows)]
    out.append(node('%s the domain is $%s$' % ('Together,' if len(rows) > 1 else 'So', words(a.value, x))))
    return out


def same(S, v):
    """The same set of numbers? (the forms may differ: Union, Interval, Complement)"""
    try:
        if sp.simplify(S.symmetric_difference(v)) == sp.EmptySet:
            return True
    except Exception:
        pass
    m, n = Member(S), Member(v)
    pts = [z + s * h for z in m.ends() + n.ends() for s in (1, -1) for h in map(mp.mpf, ('0', '1e-6', '1e-2'))] + [mp.mpf(k) / 3 for k in range(-90, 91)]
    return all(m(t) == n(t) for t in pts)


def confirm(checker, verdict):
    """Around every point where a part of f stops having a value: the answer and f agree there and just beside it."""
    p = checker.p
    d, x = p.data, p.data['x']
    if p.letters:
        return verdict
    try:
        with limit(10):
            Z = [z for z, _ in edges(d['domain'], x)] + [z for g in d['gone'] for z in zeros(g, x)]
            P = []
            for z in Z:
                c = counter(z, {x})
                P += [number(z.subs(c, k)) for k in range(-3, 4)] if c is not None else [number(z)]
    except (TimeUp, NotThisKind, NotImplementedError, TypeError, ValueError) + FAIL:
        return verdict
    holds, member = Truth(d['rels'], x, gone=d['gone']), Member(checker.answer)
    T = [z + s * h * max(1, abs(z)) for z in P for s in (1, -1) for h in map(mp.mpf, ('1e-7', '1e-4', '1e-3'))]
    bad = checker.agree(holds, member, T)
    for z in P if bad is None else ():                   # the points themselves: the value there, worked out closely
        if checker.gone(z, {}) or any(abs(number(g.subs(x, sp.Float(mp.nstr(z, 40), 40)))) < 1e-25 for g in d['gone']):
            inside = False
        else:
            inside = bool(holds(z, '1e-18'))
        checker.tried += 1
        if inside != member(z, mp.mpf('1e-7')):
            bad = z
            break
    if bad is not None:
        verdict.level, verdict.reason = 'no', 'the answer is wrong near %s = %s' % (x, mp.nstr(bad, 8))
    else:
        verdict.level, verdict.second = 'twice', 'looking closely around every point where a part of the function stops having a value'
    return verdict


TYPE = register(ProblemType('domain', read, show, None, []))       # read here; solved and checked as an inequality

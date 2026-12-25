"""The domain of a function of two or three variables:   domain(sqrt(1-x^2-y^2))   domain(log(x+y), [x, y])   domain(asin(x)+sqrt(z), [x, y, z])

The answer is the list of conditions that must all hold, written plainly: each part of the function needs its own (a root
needs what is under it to be >= 0, a logarithm more than 0, a divisor not 0, arcsin a number from -1 to 1). A condition in
one variable is solved, as -1 <= y <= 1; one in x^2 + y^2 alone is solved for x^2 + y^2; one that always holds is left
out; and g >= 0 for a g that is never positive becomes g = 0. In the plane the domain is also drawn as a shaded region.

The check compares, at thousands of points (a grid with simple numbers, which lie on edges such as x = 1 or the circle
x^2 + y^2 = 1, and random ones), whether the function has a real value with whether the conditions hold. The second
check finds points on the edge of the domain along many lines and looks just beside each.
"""
import random

import mpmath as mp
import sympy as sp

from ..clock import TimeUp, limit
from ..inequality import Member, NotThisKind, Truth, solve, words, zeros
from ..latex import Bad
from ..numeric import build
from ..problem import Answer, Problem, ProblemType, Verdict, register
from ..reader import settle
from ..roots import FAIL
from ..sample import values
from ..worked import L, node

OPS = {'<': lambda s: s < 0, '>': lambda s: s > 0, '<=': lambda s: s <= 0, '>=': lambda s: s >= 0, '!=': lambda s: s != 0, '=': lambda s: s == 0}
TEX = {'<': '<', '>': '>', '<=': r'\le', '>=': r'\ge', '!=': r'\ne', '=': '='}
FLIP = {'<': '>', '>': '<', '<=': '>=', '>=': '<=', '!=': '!=', '=': '='}
REL = {'<': sp.StrictLessThan, '>': sp.StrictGreaterThan, '<=': sp.LessThan, '>=': sp.GreaterThan, '!=': sp.Ne, '=': sp.Eq}
OF = {v: k for k, v in REL.items()}


def make(f, xs, cs, whole, t, gone_of):
    if len(xs) not in (2, 3) or not all(v.is_Symbol for v in xs) or len(set(xs)) != len(xs):
        raise Bad('please type domain(f, [x, y]) or domain(f, [x, y, z]), with two or three different letters')
    gone = gone_of(xs)
    new, assumed, _ = settle([f] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), None)
    assumed = [c for c in assumed if not c.free_symbols & {new.get(v, v) for v in xs}]     # the variables take every real value
    X = [sp.Symbol(v.name, real=True) for v in xs]
    S = {**new, **dict(zip(xs, X))}
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs if not c.free_symbols & set(xs)]
    letters = [new[k] for k in sorted(new, key=str) if k not in xs]
    p = Problem('domains', t, dict(f=f.xreplace(S), xs=X, gone=[g.xreplace(S) for g in gone]), letters, fix, assumed)
    if letters:
        v = values(letters, fix + assumed, random.Random(2), whole={s for s in letters if s.is_integer})
        if v is None:
            raise Bad('the conditions on the letters cannot be met')
        p.data['env'] = dict(v)
    return p


def show(p):
    d = p.data
    return r'\text{the domain of } f(%s) = %s' % (r',\,'.join(map(L, d['xs'])), L(d['f']))


# --- the conditions

def raw(p):
    """[(part, [(g, op)])]: what each part of f needs, as g op 0."""
    from .domain import needs
    d = p.data
    N = needs(d['f'], d['xs'], d['gone'])
    if N is None:
        raise NotThisKind('a function the solver does not know the domain of')
    out = []
    for part, need in N:
        if need[0] == 'rels':
            out.append((part, list(need[1]), chain(need[2])))
        else:
            out.append((part, [(need[1], '!=')], r'%s \ne 0' % L(need[1])))
    if d['f'].has(sp.I):                                      # sqrt(-(x - y)^2) is read as i|x - y|: real where that part is 0
        g = sp.simplify(sp.im(d['f']))
        out.append(('imaginary', [(g.args[0] if isinstance(g, sp.Abs) else g, '=')], L(g)))
    return out


def chain(shown):
    """[(-1, '<=', g), (g, '<=', 1)] as -1 <= g <= 1."""
    if len(shown) == 2 and shown[0][2] == shown[1][0]:
        return '%s %s %s %s %s' % (L(shown[0][0]), TEX[shown[0][1]], L(shown[0][2]), TEX[shown[1][1]], L(shown[1][2]))
    return r' \text{ and } '.join('%s %s %s' % (L(l), TEX[op], L(r)) for l, op, r in shown)


def always(g, op):
    """Does g op 0 hold for every real value of the variables (and the letters' conditions)?"""
    return {'>': g.is_positive, '>=': g.is_nonnegative, '<': g.is_negative, '<=': g.is_nonpositive,
            '!=': g.is_positive or g.is_negative}.get(op) is True


def written(g, op):
    """g op 0 as l op r: the constant moved over, a minus sign at the front turned round, a - b > 0 as a > b."""
    g = sp.expand(g) if g.is_polynomial() else g
    if not g.is_Add:
        return g, op, sp.Integer(0)
    c = sp.Add(*[q for q in g.args if q.is_number])
    rest = g - c
    if rest.is_Add and c == 0:                                # z - x^2 - y^2 >= 0 as z >= x^2 + y^2
        neg = sp.Add(*[q for q in rest.args if q.could_extract_minus_sign()])
        pos = rest - neg
        if neg != 0 and pos != 0:
            return pos, op, -neg
    if all(q.could_extract_minus_sign() for q in sp.Add.make_args(rest)):
        return -rest, FLIP[op], c
    return rest, op, -c


def item(g, op, p):
    """One condition, as plainly as it goes: (sympy object, words of how it was made plainer, or '')."""
    d = p.data
    xs, letters, env = d['xs'], p.letters, d.get('env')
    E = {k: mp.mpf(int(v.p)) / int(v.q) for k, v in (env or {}).items()}
    if always(g, op):
        return None, ''
    if op == '>=' and (-g).is_nonnegative or op == '<=' and g.is_nonnegative:      # -(x - y)^2 >= 0: only where it is 0
        base = [q.base if q.is_Pow else q for q in sp.Mul.make_args(sp.factor(g)) if q.has(*xs)]
        if len(base) == 1:
            return sp.Eq(*written(base[0], '=')[::2]), 'it is never positive, so only where it is $0$'
        return sp.Eq(g, 0), 'it is never positive, so only where it is $0$'
    used = [v for v in xs if g.has(v)]
    try:
        with limit(10):
            if len(used) == 1:                                        # one variable: solved
                v = used[0]
                if op == '!=':
                    Z = zeros(g, v, letters, E)
                    S = sp.Complement(sp.S.Reals, sp.FiniteSet(*Z)) if Z else sp.S.Reals
                elif op == '=':
                    S = sp.FiniteSet(*zeros(g, v, letters, E))
                else:
                    S = solve([(g, op)], v, letters, E)['value']
                if S == sp.S.Reals:
                    return None, ''
                return sp.Contains(v, S, evaluate=False), ''
            r2 = sp.Add(*[v**2 for v in used])
            u = sp.Symbol('u_', nonnegative=True)
            h = sp.simplify(g.subs(used[0], sp.sqrt(u - sp.Add(*[v**2 for v in used[1:]]))))
            if len(used) > 1 and not h.has(*xs) and op != '!=':
                U = sp.Symbol('u', real=True)
                S = solve([(h.subs(u, U), op), (-U, '<=')], U, letters, E)['value']
                if isinstance(S, sp.Set):
                    S = sp.Union(S, sp.Interval.open(-sp.oo, 0)) if S.inf == 0 and S.contains(0) == sp.true else S
                    if not isinstance(S, sp.Union) or len(S.args) <= 3:
                        return sp.Contains(r2, S, evaluate=False), 'in terms of $%s$' % L(r2)
    except (TimeUp, NotThisKind, sp.PolynomialError, NotImplementedError, TypeError, ValueError, AttributeError) + FAIL:
        pass
    l, o, r = written(g, op)
    return REL[o](l, r), ''


def made(rels, p):
    """The conditions of one part, as plainly as they go: [(sympy object, words)]. Two in the same one variable, as
    y - 1 <= 0 and y + 1 >= 0 for arccos y, are solved together."""
    used = set().union(*[g.free_symbols & set(p.data['xs']) for g, _ in rels])
    if len(rels) > 1 and len(used) == 1 and all(op in ('<', '<=', '>', '>=') for _, op in rels):
        v, = used
        E = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in (p.data.get('env') or {}).items()}
        try:
            with limit(10):
                S = solve(rels, v, p.letters, E)['value']
            return [(None, '')] if S == sp.S.Reals else [(sp.Contains(v, S, evaluate=False), '')]
        except (TimeUp, NotThisKind, NotImplementedError, TypeError, ValueError) + FAIL:
            pass
    return [item(g, op, p) for g, op in rels]


def find(p):
    out = []
    for part, rels, asked in raw(p):
        for v, _ in made(rels, p):
            if v is not None and v not in out:
                if isinstance(v, sp.Contains) and v.args[1] == sp.S.EmptySet or v == sp.false:
                    return Answer(sp.S.EmptySet, 'closed')
                out.append(v)
    return Answer(sp.Tuple(*out), 'closed')


def text(v, tex=True):
    """The conditions as LaTeX or plain text; a < x and x <= b on the same x written a < x <= b."""
    if v == sp.S.EmptySet:
        return r'\text{no point}' if tex else 'no point'
    if not v.args:
        return r'\text{every point}' if tex else 'every point'      # the steps say the whole plane, or the whole of space
    S = (lambda e: L(e)) if tex else (lambda e: str(e).replace('**', '^'))
    T = TEX if tex else {k: k for k in TEX}
    out, rels = [], list(v.args)
    used = set()
    for i, c in enumerate(rels):
        if i in used:
            continue
        if isinstance(c, sp.Contains):
            out.append(words(c.args[1], c.args[0], tex))
            continue
        op = OF[type(c)]
        j = next((j for j in range(i + 1, len(rels)) if j not in used and not isinstance(rels[j], sp.Contains) and rels[j].lhs == c.lhs and OF[type(rels[j])] in ('<', '<=', '>', '>=')
                  and op in ('<', '<=', '>', '>=') and (op[0] == '<') != (OF[type(rels[j])][0] == '<')), None)
        if j is not None:                                         # y/x <= 1 and y/x >= -1: -1 <= y/x <= 1
            used.add(j)
            lo, hi = (c, rels[j]) if op[0] == '>' else (rels[j], c)
            out.append('%s %s %s %s %s' % (S(lo.rhs), T[FLIP[OF[type(lo)]]], S(c.lhs), T[OF[type(hi)]], S(hi.rhs)))
        else:
            out.append('%s %s %s' % (S(c.lhs), T[op], S(c.rhs)))
    return (r',\quad ' if tex else ', ').join(out)


# --- the steps

def steps(p, a):
    d = p.data
    try:
        with limit(30):
            rows = []
            for part, rels, asked in raw(p):
                M = made(rels, p)
                if all(v is None for v, _ in M):
                    said = 'which holds everywhere'
                else:
                    kept = sp.Tuple(*[v for v, _ in M if v is not None])
                    why = next((w for _, w in M if w), '')
                    said = '' if text(kept).replace(' ', '').replace(r'\neq', r'\ne') == asked.replace(' ', '') else '%sthat is $%s$' % (why + ', ' if why else '', text(kept))
                said = ', ' + said if said.startswith('which') else ': ' + said if said else ''
                if part == 'imaginary':
                    rows.append(node('As typed, the function is $%s$, so its imaginary part $%s$ must be $0$%s' % (L(d['f']), asked, said)))
                elif part is None:
                    rows.append(node('As typed, the function divides by $%s$, which must not be $0$%s' % (L(rels[0][0]), said)))
                else:
                    rows.append(node('$%s$ needs $%s$%s' % (L(part), asked, said)))
    except (TimeUp, NotThisKind, TypeError, ValueError) + FAIL:
        return []
    if not rows:
        return [node('Every part of the function has a value at every point, so the domain is %s' % ('the whole plane' if len(d['xs']) == 2 else 'the whole of space'))]
    whole = 'the whole plane' if len(d['xs']) == 2 else 'the whole of space'
    last = '%s the domain is %s' % ('Together,' if len(rows) > 1 else 'So', whole if a.value == sp.Tuple() else '$%s$' % text(a.value))
    return [node('The function has a real value where each of its parts has one', rows), node(last)]


# --- the check

class Inside:
    """Do the answer's conditions hold at a point?"""

    def __init__(self, v, xs, env):
        self.empty = v == sp.S.EmptySet
        self.parts, self.env = [], env
        for c in ([] if self.empty else v.args):
            if isinstance(c, sp.Contains):
                self.parts.append(('in', build(c.args[0]), Member(c.args[1], env)))
            else:
                self.parts.append(('rel', build(c.lhs - c.rhs), OPS[OF[type(c)]]))

    def __call__(self, P):
        if self.empty:
            return False
        with mp.workdps(40):
            for kind, F, test in self.parts:
                try:
                    z = mp.mpmathify(F({**self.env, **P}))
                except FAIL:
                    return False
                if not mp.isfinite(z) or abs(mp.im(z)) > mp.mpf('1e-15') * (1 + abs(z)):
                    return False
                z = mp.re(z)
                if kind == 'in':
                    if not test(z, mp.mpf('1e-25')):
                        return False
                elif not test(0 if abs(z) < mp.mpf('1e-25') else mp.sign(z)):
                    return False
        return True


class Checker:
    def __init__(self, p, seed=7, seconds=20):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def envs(self, n=3):
        p = self.p
        if not p.letters:
            return [{}]
        out = []
        one = {s: sp.Integer(1) for s in p.letters}                 # with 1 the grid lies on edges such as x^2 + y^2 = a^2
        if all(bool(c.subs(one)) is True for c in p.conditions + p.assumed):
            out.append({s: mp.mpf(1) for s in p.letters})
        for k in range(n):
            v = values(p.letters, p.conditions + p.assumed, random.Random(11 + k), whole={s for s in p.letters if s.is_integer})
            if v is not None:
                out.append({s: mp.mpf(int(z.p)) / int(z.q) for s, z in v.items()})
        return out or [{}]

    def real(self, env):
        d = self.p.data
        x, rest = d['xs'][0], d['xs'][1:]
        T = Truth([(d['f'], 'real')], x, env, d['gone'])

        def has(P):
            T.env = {**env, **{v: P[v] for v in rest}}
            return bool(T(P[x], '1e-22'))
        return has

    def points(self, n):
        with mp.workdps(40):                                    # as the values are worked out: pi rounded to 15 digits makes sin(pi) -1e-16
            return self._points(n)

    def _points(self, n):
        xs = self.p.data['xs']
        k = len(xs)
        step = [mp.mpf(i) / 4 for i in range(-12, 13)] if k == 2 else [mp.mpf(i) / 2 for i in range(-4, 5)]
        import itertools
        P = [dict(zip(xs, c)) for c in itertools.product(step, repeat=k)]
        P += [{v: mp.mpf(self.rng.uniform(-5, 5)) for v in xs} for _ in range(n)]
        P += [{v: mp.mpf(self.rng.uniform(-60, 60)) for v in xs} for _ in range(n // 8)]
        P += [{v: mp.mpf(self.rng.choice([-1, 1]) * self.rng.choice([1, 2, 3, 4]) * mp.pi / 2) if self.rng.random() < .5 else mp.mpf(self.rng.uniform(-6, 6)) for v in xs} for _ in range(n // 8)]
        return P

    def check(self, ans, quick=False):
        self.answer = ans.value
        try:
            with limit(self.seconds):
                for env in self.envs():
                    has, inside = self.real(env), Inside(ans.value, self.p.data['xs'], env)
                    for P in self.points(600 if quick else 2000):
                        if has(P) != inside(P):
                            return Verdict('wrong', self.say(P, has(P)))
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL + (NotThisKind,) as e:
            return Verdict('no', 'the answer could not be checked: %s' % e)
        return Verdict('yes', '', [])

    def say(self, P, real):
        xs = self.p.data['xs']
        at = '(%s) = (%s)' % (', '.join(map(str, xs)), ', '.join(mp.nstr(P[v], 8) for v in xs))
        return 'at %s the function %s, but the answer says otherwise' % (at, 'has a real value' if real else 'has no real value')

    def confirm(self, verdict, seconds=12):
        """Points on the edge of the domain, found along lines between random points, and just beside each."""
        xs = self.p.data['xs']
        try:
            with limit(seconds):
                for env in self.envs(2):
                    has, inside = self.real(env), Inside(self.answer, xs, env)
                    found = 0
                    for _ in range(400):
                        A = {v: mp.mpf(self.rng.uniform(-4, 4)) for v in xs}
                        B = {v: mp.mpf(self.rng.uniform(-4, 4)) for v in xs}
                        at = lambda s: {v: A[v] + s * (B[v] - A[v]) for v in xs}
                        lo, hi = mp.mpf(0), mp.mpf(1)
                        a = has(at(lo))
                        if a == has(at(hi)):
                            continue
                        for _ in range(60):
                            mid = (lo + hi) / 2
                            if has(at(mid)) == a:
                                lo = mid
                            else:
                                hi = mid
                        found += 1
                        for s in (lo - mp.mpf('1e-9'), hi + mp.mpf('1e-9'), lo - mp.mpf('1e-6'), hi + mp.mpf('1e-6')):
                            P = at(s)
                            if has(P) != inside(P):
                                verdict.level, verdict.reason = 'no', 'the answer is wrong near the edge: ' + self.say(P, has(P))
                                return verdict
        except TimeUp:
            return verdict
        except FAIL + (NotThisKind,):
            return verdict
        verdict.level, verdict.second = 'twice', 'looking just beside points on the edge of the domain, found along many lines'
        return verdict


def describe(p, a, v):
    out = dict(noun='domain', found='Found', columns=['', ''])
    if a is not None:
        out['statement'] = r'%s:\quad %s' % (show(p), text(a.value))
        out['tex'], out['text'] = text(a.value), text(a.value, False)
    out['check'] = ('At thousands of points, among them a grid of simple numbers that lie on edges such as x = 1, the function has a real value exactly where the conditions hold.'
                    + (' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else ''))
    return out


def picture(p):
    """The domain in the plane, shaded, from the conditions of each part (g != 0 as g^2 > 0)."""
    from .shaded import draw
    d = p.data
    if len(d['xs']) != 2 or p.letters:
        return None
    shown = []
    for part, rels, asked in raw(p):
        for g, op in rels:
            if op == '=' or part == 'imaginary':
                return None
            shown.append([(g**2, '>', 0)] if op == '!=' else [(g, op, 0)])
    if not shown:
        return None
    pic = draw(shown, d['xs'], seconds=10)
    return pic if pic['shade'] else None


TYPE = register(ProblemType('domains', lambda t: None, show, Checker, ['closed']))      # read by domain(...) in domain.py

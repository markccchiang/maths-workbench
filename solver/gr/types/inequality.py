"""Inequalities:   solve(x^2-3*x+2>0, x)   solve(1<x^2<=4, x)   solve([x^2<9, x>1], x)

The unknown is a real number. The answer is a set of intervals (see gr/inequality.py), checked by trying the inequality at
several thousand numbers; the second check looks closely around every point where the two sides are equal.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..inequality import OPS, TEX, Member, NotThisKind, Truth, intervals, sampled, words
from ..isolate import compare
from ..latex import Bad
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import settle
from ..roots import FAIL, grid, scan
from ..sample import values

SIGN = re.compile(r'(<=|>=|=<|=>|≤|≥|<|>)')
SAME = {'=<': '<=', '=>': '>=', '≤': '<=', '≥': '>='}
FLIP = {sp.StrictLessThan: '<', sp.StrictGreaterThan: '>', sp.LessThan: '<=', sp.GreaterThan: '>='}


def is_one(t):
    return bool(SIGN.search(t))


def problem(P, commas, cs, whole, t):
    """Called by the reader of solve(...) when the first part holds < or >."""
    if len(P) == 1:                                          # solve(x^2<4): only one letter
        names = set().union(*[plain.read(e).free_symbols for q in commas(P[0].strip().strip('[]{}')) for e in SIGN.split(q)[::2] if '=' not in e])
        P = P + [str(*names)] if len(names) == 1 else P
    if len(P) != 2:
        raise Bad('please type solve(inequality, x)')
    strip = lambda q: q.strip()[1:-1] if q.strip()[:1] in '[{' else q
    xs = [plain.read(q) for q in commas(strip(P[1]))]
    if len(xs) == 2 and all(x.is_Symbol for x in xs) and xs[0] != xs[1]:                # a region in the plane
        from .shaded import make
        return make(commas(strip(P[0])), xs, {c.lhs: c.rhs for c in cs if isinstance(c, sp.Eq)}, None, t)
    if len(xs) != 1 or not xs[0].is_Symbol:
        raise Bad('inequalities can have one unknown, as in solve(x^2<4, x), or two, as in solve([x+y<4, y>x^2], [x,y])')
    x = xs[0]
    rels = []
    plain.DIVISORS.clear()
    for q in commas(strip(P[0])):
        s = SIGN.split(q)
        if len(s) < 3 or '=' in ''.join(s[::2]) or '!' in q:
            raise Bad('each part must be an inequality with <, >, <= or >=')
        E = [plain.read(e) for e in s[::2]]
        rels += [(E[i], SAME.get(op, op), E[i + 1]) for i, op in enumerate(s[1::2])]
    gone = plain.divisors([x], [l - r for l, _, r in rels])
    own = [c for c in cs if x in c.free_symbols]             # solve(x^2<4, x) for x>0
    for c in own:
        if type(c) not in FLIP:
            raise Bad('cannot use the condition %s here' % c)
        if not c.has(sp.oo, -sp.oo):
            rels.append((c.lhs, FLIP[type(c)], c.rhs))
    cs = [c for c in cs if c not in own]
    if len(rels) > 6:
        raise Bad('up to six inequalities, please')
    if not any(x in (l - r).free_symbols for l, _, r in rels) and any((l - r).free_symbols for l, _, r in rels):
        raise Bad('the unknown %s does not appear' % x)
    new, assumed, _ = settle([l + r for l, _, r in rels] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    shown = [(l.xreplace(S), op, r.xreplace(S)) for l, op, r in rels]
    letters = [new[k] for k in sorted(new, key=str)]
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    p = Problem('inequality', t, dict(rels=[(l - r, op) for l, op, r in shown], shown=shown, x=X, gone=[g.xreplace(S) for g in gone]), letters, fix, assumed)
    if letters:
        v = values(letters, fix + assumed, random.Random(2), whole={s for s in letters if s.is_integer})
        if v is None:
            raise Bad('the conditions on the letters cannot be met')
        p.data['env'] = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
    return p


def show(p):
    if p.data.get('domain') is not None:
        from .domain import show as domain
        return domain(p)
    L = lambda e: sp.latex(e, ln_notation=True)
    out, R = [], p.data['shown']
    for i, (l, op, r) in enumerate(R):
        if i and R[i - 1][2] == l and op[0] == R[i - 1][1][0]:          # a < x < b was typed in one piece
            out[-1] += ' %s %s' % (TEX[op], L(r))
        else:
            out.append('%s %s %s' % (L(l), TEX[op], L(r)))
    return ',\\quad '.join(out)


class Checker:
    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0
        self.tried = 0

    def prepare(self, n=3):
        return []

    def envs(self, n, more=()):
        if not self.p.letters:
            return [{}]
        return sampled(self.p, n, self.rng, more)

    def agree(self, holds, member, points):
        """None, or a number where the inequality and the answer say different things."""
        for t in points:
            self.tried += 1
            if bool(holds(t)) != member(t):
                return t
        return None

    def check(self, ans, quick=False):
        self.answer = ans.value
        d = self.p.data
        self.tried = 0
        try:
            with limit(self.seconds):
                for env in self.envs(5, ans.conditions):
                    holds, member = Truth(d['rels'], d['x'], env, d['gone']), Member(ans.value, env)
                    P = [z + s * h * max(1, abs(z)) for z in member.ends() for s in (1, -1) for h in map(mp.mpf, ('1e-9', '1e-5', '1e-2'))]
                    X = grid()
                    bad = self.agree(holds, member, P + (X[::5] if self.p.letters or quick else X))
                    if bad is None:                          # the ends themselves: included or not
                        for z in member.ends():
                            near = [Truth(d['rels'], d['x'], env, d['gone']).sign(i, z, '1e-18') for i in range(len(d['rels']))]
                            if None in near or 0 in near:
                                inside = bool(holds(z, '1e-18')) if not self.gone(z, env) else False
                                if inside != member(z):
                                    bad = z
                    if bad is not None:
                        return Verdict('wrong', 'the inequality is %s at %s = %s, but the answer says otherwise' % ('true' if holds(bad) else 'false', d['x'], mp.nstr(bad, 8)))
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL + (NotThisKind,) as e:
            return Verdict('no', 'the answer could not be checked: %s' % e)
        return Verdict('yes', '', [])

    def gone(self, z, env):
        """Does a side have a pole at z? (there a value calculated with rounding is huge, not missing)"""
        with mp.workdps(40):
            from ..numeric import build
            for f, _ in self.p.data['rels']:
                F = build(f)
                try:
                    v = [abs(F({**env, self.p.data['x']: z + s * mp.mpf(h)})) for s in (1, -1) for h in ('1e-14', '1e-12')]
                except FAIL:
                    continue
                if max(v[0], v[2]) > 50 * max(1, min(v[1], v[3])) and max(v) > 1e8:
                    return True
        return False

    def confirm(self, verdict, seconds=8):
        """Around every point where two sides are equal, found by the search for real solutions."""
        d = self.p.data
        if d.get('domain') is not None:
            from .domain import confirm
            return confirm(self, verdict)
        if self.p.letters:
            return verdict
        holds, member = Truth(d['rels'], d['x'], gone=d['gone']), Member(self.answer)
        P, roots, ends = [], {}, member.ends()
        for i, (f, _) in enumerate(d['rels']):
            if not f.has(d['x']):
                continue
            R = scan(f, d['x'])
            if R is None:
                return verdict
            roots[i] = R
            P += [r + s * h * max(1, abs(r)) for r, _ in R for s in (1, -1) for h in map(mp.mpf, ('1e-7', '1e-4', '1e-3'))]
        bad, sure = self.agree(holds, member, P), True
        for i, R in roots.items():                           # and the search itself against interval arithmetic
            kind, r = compare(d['rels'][i][0], d['x'], {}, lambda m, tol: any(abs(m - q) < tol for q, _ in R) or any(abs(m - z) < tol for z in ends))
            sure = sure and kind == 'all'
            if kind == 'lost' and bad is None and not member.T:
                bad = r
        for i, (f, op) in enumerate(d['rels']):              # the ends: where two sides are equal the sign alone decides
            for r, _ in roots.get(i, ()):
                rest = [OPS[o](s) if (s := holds.sign(j, r)) is not None else False for j, (_, o) in enumerate(d['rels']) if j != i]
                if bad is None and holds.sign(i, r, '1e-8') is not None and not any(abs(r - q) < 1e-6 for j, R in roots.items() if j != i for q, _ in R):
                    self.tried += 1
                    if member(r, mp.mpf('1e-7')) != ('=' in op and all(rest)):
                        bad = r
        if bad is not None:
            verdict.level, verdict.reason = 'no', 'the answer is wrong near %s = %s' % (d['x'], mp.nstr(bad, 8))
        else:
            verdict.level, verdict.second = 'twice', 'looking closely around every point where two sides are equal' + (
                ', after interval arithmetic had shown that there are no others between −50 and 50' if sure else '')
        return verdict


def describe(p, a, v):
    out = dict(noun='solution', found='Found', columns=['', ''])
    if a is not None:
        x = p.data['x']
        try:
            out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), words(a.value, x))
            out['text'], out['tex'] = words(a.value, x, False), words(a.value, x)
            s = intervals(a.value)
            if s:
                out['more'] = ['As %s: $%s \\in %s$' % ('intervals' if r'\cup' in s else 'an interval', sp.latex(x), s)]
        except NotThisKind:
            pass
    if p.data.get('domain') is not None:
        out['noun'] = 'domain'
        out['check'] = 'The function was worked out at several thousand numbers, close around each end of the answer as well. It has a real value at those in the answer and none at the others.' + (
            ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
        return out
    out['check'] = 'The inequality was tried at several thousand numbers, close around each end of the answer as well. It is true at those in the answer and false at the others.' + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    return out


TYPE = register(ProblemType('inequality', lambda t: None, show, Checker, ['signs', 'sympy']))      # read by solve(...) in everyday.py

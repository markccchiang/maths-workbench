"""Where an answer holds: conditions the engines did not mention, and special values of the letters.

explore   tries the answer at many more values of the letters, small and large, and finds the condition that separates the
          values where it holds from those where it does not, such as a < 1 or x < 2 pi.
special   values of the letters at which the answer breaks down although the problem does not, such as a = b in
          sin((a - b)x)/(a - b). Each is returned with the text of the problem for that case.
"""
import itertools
import math
import random
import time

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from .numeric import CannotEvaluate, cond, value
from .problem import Answer

FAIL = (CannotEvaluate, ValueError, ZeroDivisionError, TypeError, OverflowError, mp.mp.NoConvergence, ArithmeticError)
SIZES = ('1/8', '1/3', '4/5', '3/2', '3', '7', '12')


def num(v):
    return {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}


def meets(tests, v):
    try:
        return all(t(num(v)) for t in tests)
    except FAIL:
        return False


def tests_of(conds):
    out = []
    for c in conds:
        try:
            out.append(cond(c))
        except CannotEvaluate:
            pass
    return out


def wide(letters, tests, rng, n):
    """Values spread over several sizes, every letter on its own, negative ones too where they are allowed."""
    out = []
    for i in range(n * 40):
        v = {}
        for s in letters:
            if s.is_integer:
                v[s] = sp.Integer(rng.randint(0 if not s.is_positive else 1, 7))
            else:
                v[s] = sp.Rational(rng.choice(SIZES)) * sp.Rational(rng.randint(85, 115), 100)
            if not s.is_positive and rng.random() < .45:
                v[s] = -v[s]
        if meets(tests, v):
            out.append(v)
            if len(out) == n:
                break
    return out


def label(ans, checker, v, seconds=1):
    if hasattr(checker, 'compare'):                          # limits, derivatives, simplified forms
        from .types.everyday import close
        try:
            with limit(2), mp.workdps(30):
                if checker.p.type == 'limit' and ans.value != sp.oo and any(checker.approaches(checker.walk(num(v), s), mp.inf) for s in checker.sides()):
                    return False
                y, r = checker.compare(ans.value, v)
            return None if y is None or r is None else True if close(y, r) else False if not close(y, r, mp.mpf('1e-5')) else None
        except (TimeUp,) + FAIL:
            return None
    return measured(ans, checker, v, seconds)


def measured(ans, checker, v, seconds=1):
    """True where the answer holds, False where it does not (another value, or nothing to compare with), None if unknown."""
    before = checker.divergent
    y, e = checker.calculate(v, seconds)
    if y is None:
        return False if checker.divergent > before else None
    try:
        with limit(2), mp.workdps(20):
            r = value(ans.value, num(v))
    except (TimeUp,) + FAIL:
        return None
    if not mp.isfinite(r) or float(e) > 1e-4 * abs(y) + 1e-12:
        return None
    gap = abs(y - r)
    if gap <= max(1e-8, 100 * float(e) / max(abs(y), 1e-30)) * max(abs(y), 1e-9):
        return True
    return False if gap > 1e-5 * max(abs(y), 1e-6) else None


def edges(e, letters):
    """{letter: places where a denominator of the answer is 0}, as 4/3 for 1/(9*s^2 - 16) or 3*a/4 for 1/(16*s^2 - 9*a^2): there the conditions often begin."""
    out = {}
    for g in vanishing(to_sympy(e), set(letters)):
        if len(g.free_symbols) > 2:
            continue
        for s in sorted(g.free_symbols, key=str):
            if s.is_integer:
                continue
            x = sp.Dummy('x')
            try:
                P = sp.Poly(g.subs(s, x), x)
                zs = [sp.re(z) if z.is_number else z for z in (sp.roots(P) if P.degree() <= 4 else {})]
            except Exception:
                continue
            for z in zs:
                z = sp.simplify(z)
                if z != 0 and not z.has(sp.I, x) and z.is_real is not False and not (s.is_positive and z.is_negative) and z not in out.setdefault(s, []):
                    out[s].append(z)
    return out


def candidates(letters, own={}):
    """Simple conditions, simplest first. own: more places to try, from edges()."""
    real = [s for s in letters if not s.is_integer]
    C = [sp.Integer(1), sp.pi, 2 * sp.pi, sp.Integer(2), sp.Rational(1, 2), sp.pi / 2, sp.Integer(3), sp.Rational(3, 2), sp.Rational(1, 3), sp.Integer(4), sp.Rational(1, 4)]
    out = []
    for s in letters:
        D = ([sp.Integer(0)] + C + [-c for c in C]) if not s.is_positive else C
        for c in D:
            out += [sp.Lt(s, c), sp.Gt(s, c)]
        if not s.is_positive:
            out += [sp.Lt(sp.Abs(s), c) for c in C]
    for s in letters:
        for z in own.get(s, []):
            out += [c for c in (sp.Lt(s, z), sp.Gt(s, z)) if c not in out]
    for s, t in itertools.permutations(letters, 2):
        out += [sp.Lt(s, t)]
    for s, t in itertools.combinations(letters, 2):
        out += [sp.Ne(s, t)] + [f(s + t, c) for c in C[:4] for f in (sp.Lt, sp.Gt)] + [f(s * t, c) for c in C[:4] for f in (sp.Lt, sp.Gt)]
    for s, t in itertools.permutations(letters, 2):
        out += [sp.Lt(s, t + 1), sp.Gt(s, t + 1), sp.Lt(s, 2 * t), sp.Gt(s, 2 * t), sp.Lt(s**2, 4 * t), sp.Gt(s**2, 4 * t), sp.Lt(s**2, t), sp.Gt(s**2, t)]
    if len(real) >= 3:
        for s, t, u in itertools.permutations(real, 3):
            if str(t) < str(u):
                out += [sp.Lt(s, t + u), sp.Gt(s, t + u)]
    return [c for c in out if c not in (sp.true, sp.false)]


def near(c, v, letters, tests, rng, far=sp.Rational(1, 12)):
    """Two values just inside and just outside the condition, from v, by moving one letter to the edge."""
    g = c.lhs - c.rhs
    for s in sorted(c.free_symbols, key=str):
        try:
            edge = [z for z in sp.solve(g.subs({k: w for k, w in v.items() if k != s}), s) if z.is_real]
        except Exception:
            continue
        for z in edge:
            for h in (1, -1):
                step = sp.Integer(1) if s.is_integer else far * max(sp.Rational(1, 4), abs(sp.nsimplify(round(float(z), 6), rational=True)))
                w = {**v, s: (sp.floor(z) + (h if h > 0 or z == sp.floor(z) else 0)) if s.is_integer else sp.nsimplify(round(float(z), 6), rational=True) + h * step}
                if all(q.is_Rational for q in w.values()) and meets(tests, w):
                    yield w


def explore(p, ans, checker, seconds=6):
    """(conditions to add, None), or (None, a sample where the answer fails) when no simple condition explains it."""
    if not p.letters or p.type not in ('integral', 'multiple', 'region', 'sum', 'transform', 'limit'):
        return [], None
    end = time.monotonic() + seconds
    rng = random.Random(11)
    tests = tests_of(p.conditions + p.assumed + list(ans.conditions))
    seen = []
    for v, y, _ in list(checker.done) if p.type != 'limit' else ():
        if meets(tests, v):
            seen.append((v, label(ans, checker, v) if y is not None else None))

    def look(vs):
        for v in vs:
            if time.monotonic() > end:
                return
            if any(v == w for w, _ in seen):
                continue
            seen.append((v, label(ans, checker, v, max(.3, min(1.5, end - time.monotonic())))))
    own = edges(ans.value, p.letters) if isinstance(ans.value, sp.Expr) else {}
    look(w for s, zs in own.items() for z in zs if z.is_Rational for q in ('5/4', '4/5') for w in [{**(seen[0][0] if seen else {}), s: z * sp.Rational(q)}] if set(w) == set(p.letters) and meets(tests, w))
    look(wide(p.letters, tests, rng, 8 + 4 * len(p.letters)))
    good, bad = ([v for v, q in seen if q is want] for want in (True, False))
    if not bad:
        return [], None
    if not good:
        return None, bad[0]
    end = max(end, time.monotonic() + 5)
    left = [(c, cond(c)) for c in candidates(p.letters, own)]
    tried = set()
    for _ in range(14):
        good, bad = ([num(v) for v, q in seen if q is want] for want in (True, False))
        left = [(c, t) for c, t in left if all(t(v) for v in good) and not any(t(v) for v in bad)]
        if not left or time.monotonic() > end:
            break
        c, t = left[0]
        if c in tried:
            inside = [v for v, q in seen if q is not None]
            return [c], None if inside else None
        tried.add(c)
        base = [v for v, q in seen if q is True][:2]
        if not isinstance(c, sp.Ne):
            look(w for v in base for w in near(c, v, p.letters, tests, rng, sp.Rational(1, 2) if p.type == 'limit' else sp.Rational(1, 12)))
    if left:
        return [left[0][0]], None
    return None, next(v for v, q in seen if q is False)


def narrowed(p, ans, checker, seconds=6):
    """An answer the check found wrong at some values of the letters and right at others, with the condition that separates
    them (pi/2 for a > 0, offered for a real), or None."""
    try:
        more, _ = explore(p, ans, checker, seconds)
    except (TimeUp, Exception):
        return None
    if not more:
        return None
    return Answer(ans.value, ans.engine, list(ans.conditions) + more, ans.entry, ans.steps)


def agreed(p, ans, verdict, checker, others=()):
    """The answer with the conditions it needs, or the next of the checked answers that has no unexplained failure."""
    first = None
    for a, v in [(ans, verdict)] + [q for q in others if q[0] is not ans][:2]:
        try:
            more, fails = explore(p, a, checker)
        except (TimeUp, Exception):
            return a, v
        if more is not None:
            if more:
                a = Answer(a.value, a.engine, [c for c in a.conditions] + more, a.entry, a.steps)
                v.note = 'The condition was found by comparing the answer with numbers at many values of the letters.'
            return a, v
        first = first or (a, v, fails)
    a, v, fails = first
    v.level, v.second = 'partial', ''
    v.note = 'The answer does not hold for every value of the letters. It fails, for example, at %s.' % ', '.join('%s = %s' % (k, z) for k, z in sorted(fails.items(), key=str))
    return a, v



JOINED = ('integral', 'sum', 'transform', 'limit')


def opposite(c):
    """The strict opposite of a < b or a >= b: a > b, a < b."""
    if isinstance(c, (sp.StrictLessThan, sp.LessThan)):
        return sp.Gt(c.lhs, c.rhs)
    if isinstance(c, (sp.StrictGreaterThan, sp.GreaterThan)):
        return sp.Lt(c.lhs, c.rhs)
    return None


def plainer(c):
    """arg(a) = 0 or |arg(a)| = 0 for a real a, as engines write it: a > 0."""
    if isinstance(c, sp.Eq) and c.rhs == 0:
        u = c.lhs.args[0] if isinstance(c.lhs, sp.Abs) else c.lhs
        if isinstance(u, sp.arg) and u.args[0].is_Symbol and u.args[0].is_real:
            return sp.Gt(u.args[0], 0)
    return c


def own_condition(p, a):
    """The one condition of the answer that the problem did not give, as a > 0 for pi/2 when a may be any real; else None."""
    from .present import implied
    known = set(p.conditions + p.assumed)
    mine = [c for c in a.conditions if c not in known]
    if len(mine) != 1:
        return None
    c = plainer(mine[0])
    if opposite(c) is None or not c.free_symbols or not c.free_symbols <= set(p.letters) or implied(c, p):
        return None
    return c


def tidier(c, F, G, letters, tests):
    """A form without cases that has the values of F where c holds and of G where it does not, as pi*sign(a)/2 or 2*pi/|a^2 - 1|; else None."""
    u = c.gts - c.lts                                          # positive where c holds
    forms = [F * sp.sign(u)]
    if u.free_symbols and isinstance(F, sp.Expr) and F.has(u):
        forms.insert(0, F.subs(u, sp.Abs(u)))
    for s in u.free_symbols if len(u.free_symbols) == 1 else ():
        for w in (F, G):
            forms += [w.subs(s, sp.Abs(s)), w.subs(s, sp.Abs(s)) * sp.sign(s)]
    rng = random.Random(7)
    vs = wide(sorted(letters, key=str), tests, rng, 16)
    inside = [v for v in vs if meets([cond(c)], v)]
    if not inside or len(inside) == len(vs):
        return None
    for h in sorted(dict.fromkeys(forms), key=sp.count_ops):
        try:
            with limit(3), mp.workdps(30):
                if all(abs(value(h, num(v)) - value(F if v in inside else G, num(v))) <= mp.mpf(10)**-20 * (1 + abs(value(F if v in inside else G, num(v)))) for v in vs):
                    return h
        except (TimeUp,) + FAIL:
            continue
    return None


def joined(p, r, solve_rest, seconds=20):
    """When the answer holds only under a condition the problem did not give (pi/2 for a > 0, asked for every real a), the
    problem is solved again under the opposite condition and the two answers are put together, as pi*sign(a)/2. Returns r,
    changed when the whole answer passes the check."""
    a, v = r['answer'], r['verdict']
    if a is None or v is None or v.level not in ('yes', 'twice') or p.type not in JOINED or set(p.data) & {'inner', 'halves'} or not p.letters:
        return r
    c = own_condition(p, a)
    if c is None:
        return one_period(p, r) or r
    from .reader import read, split_conditions
    body, words = split_conditions(p.text)
    n = opposite(c).canonical
    try:
        q = read('%s for %s%s' % (body, words + ', ' if words else '', str(n).replace('**', '^')))
        s = solve_rest(q, seconds)
    except Exception:
        return r
    b, w = s['answer'], s['verdict']
    if b is None or w is None or w.level not in ('yes', 'twice') or [x for x in b.conditions if x not in set(q.conditions + q.assumed)]:
        return repeated(p, r, c) or r
    same = {t: u for t in q.letters for u in p.letters if t.name == u.name}       # a may be real there, as with a^2 > 1
    F, G = a.value, b.value.xreplace(same)
    rest = [x for x in a.conditions if plainer(x) != c]
    tests = tests_of(p.conditions + p.assumed)
    try:
        with limit(8):
            h = tidier(c, F, G, p.letters, tests)
    except (TimeUp, Exception):
        h = None
    checker = r['checker']
    for e in ([h] if h is not None else []) + [sp.Piecewise((F, c), (G, True))]:
        new = Answer(e, a.engine, rest, '', [])
        got = checker.check(new)
        if got.level == 'yes':
            got = checker.confirm(got)
        if got.level in ('yes', 'twice'):
            got.note = 'The answer for %s was found by solving the problem again for those values of the letters.' % str(n).replace('**', '^')
            return dict(r, answer=new, verdict=got, good=[(new, got)], seconds=r['seconds'] + s['seconds'], tried=r['tried'] + s['tried'])
    return r



def period(p, s):
    """2 pi or pi when the summand of a sum repeats with that period in the letter s, else None."""
    f, k = to_sympy(p.data['f']), p.data['x']
    rng = random.Random(4)
    for P in (2 * sp.pi, sp.pi):
        try:
            if all(abs(complex(sp.N((f.subs(s, s + P) - f).subs({k: j, s: sp.Rational(rng.randint(-300, 300), 97)}), 30))) < 1e-20 for j in (1, 2, 3, 5, 8)):
                return P
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


def repeated(p, r, c):
    """A sum that repeats in its one letter, as cos(k a)/k^2 does with period 2 pi, whose answer holds on one side of an edge
    only, as for a <= 2 pi: the answer shifted by whole periods over the rest of the range, as cases, or in one formula with
    floor. Returns r changed, or None."""
    if p.type != 'sum' or len(p.letters) != 1 or c.free_symbols != set(p.letters):
        return None
    s = p.letters[0]
    up = c.lts == s and c.gts.is_number                       # s <= L: the answer holds below L
    if not (up or c.gts == s and c.lts.is_number):
        return None
    P = period(p, s)
    if P is None:
        return None
    L, h = (c.gts, 1) if up else (c.lts, -1)
    F = r['answer'].value
    tests = tests_of(p.conditions + p.assumed)
    cases = [(F, c)]
    for j in range(1, 4):
        mid = L + h * (j - sp.Rational(1, 2)) * P
        if not meets(tests, {s: sp.nsimplify(round(float(mid), 6), rational=True)}):
            break
        cases.append((F.subs(s, s - h * j * P), (sp.Le if up else sp.Ge)(s, L + h * j * P)))
    forms = [F.subs(s, s - P * sp.floor((s - L + (P if up else 0)) / P))]
    if 1 < len(cases) < 4:
        forms.insert(0, sp.Piecewise(*cases[:-1], (cases[-1][0], True)))
    checker = r['checker']
    a = r['answer']
    rest = [x for x in a.conditions if x != c]
    for e in forms:
        new = Answer(e, a.engine, rest, '', [])
        got = checker.check(new)
        if got.level == 'yes':
            got = checker.confirm(got)
        if got.level in ('yes', 'twice'):
            got.note = 'The sum repeats in %s with period %s, so the answer is carried over from one period to the next.' % (s, str(P).replace('*', ' '))
            return dict(r, answer=new, verdict=got, good=[(new, got)])
    return None



def one_period(p, r):
    """A repeating sum whose answer holds for lo <= s <= lo + P, one whole period: in one formula for every s, with floor."""
    a = r['answer']
    known = set(p.conditions + p.assumed)
    mine = [c for c in a.conditions if c not in known]
    if p.type != 'sum' or len(p.letters) != 1 or len(mine) != 2 or not all(isinstance(c, (sp.LessThan, sp.GreaterThan)) for c in mine):
        return None                                           # with < the edges are left out: there the sum may differ
    s = p.letters[0]
    lo = [c.lts for c in mine if c.gts == s and c.lts.is_number]
    hi = [c.gts for c in mine if c.lts == s and c.gts.is_number]
    P = period(p, s) if len(lo) == len(hi) == 1 else None
    if P is None or sp.simplify(hi[0] - lo[0] - P) != 0:
        return None
    new = Answer(a.value.subs(s, s - P * sp.floor((s - lo[0]) / P)), a.engine, [], '', [])
    got = r['checker'].check(new)
    if got.level == 'yes':
        got = r['checker'].confirm(got)
    if got.level not in ('yes', 'twice'):
        return None
    w = lambda e: str(e).replace('**', '^').replace('*', ' ')
    got.note = ('The sum repeats in %s with period %s, so the answer for %s <= %s <= %s is carried over to every %s: in it, %s is %s moved into that period.'
                % (s, w(P), w(lo[0]), s, w(hi[0]), s, w(s - P * sp.floor((s - lo[0]) / P)), s))
    return dict(r, answer=new, verdict=got, good=[(new, got)])


# --- special values

def vanishing(e, own):
    """Expressions in the letters alone (own) that must not be zero for e to make sense."""
    out = []
    for t in sp.preorder_traversal(sp.sympify(e)):
        g = None
        if isinstance(t, sp.Pow) and t.exp.could_extract_minus_sign() and t.exp.is_number:
            g = t.base
        elif isinstance(t, sp.atan2):
            continue
        if g is None or not g.free_symbols or not g.free_symbols <= own:
            continue
        try:
            parts = [q for q, _ in sp.factor_list(g)[1]]
        except Exception:
            parts = [g]
        out += [q for q in parts if q not in out and -q not in out]
    return out


def smaller(A):
    """Where the rank of A drops: the common factors of its largest minors that are not always zero."""
    if max(A.shape) > 5:
        return []
    for r in range(min(A.shape), 0, -1):
        minors = [sp.factor(A[list(i), list(j)].det()) for i in itertools.combinations(range(A.rows), r) for j in itertools.combinations(range(A.cols), r)]
        minors = [m for m in minors if sp.expand(m) != 0]
        if minors:
            g = minors[0]
            for m in minors[1:]:
                g = sp.gcd(g, m)
            return [q for q, _ in sp.factor_list(g)[1]]
    return []


def of_matrix(p):
    """What must not be zero for the rank, the null space and the eigenvectors to stay as given."""
    A, op = sp.Matrix(p.data['A']), p.data['op']
    if op in ('rank', 'rref', 'nullspace'):
        return smaller(A)
    if op == 'eigenvectors':
        t = sp.Dummy('t')
        f = [q for q, _ in sp.factor_list(sp.expand((t * sp.eye(A.rows) - A).det()))[1] if q.has(t)]          # each once: eigenvalues that are always equal are no special case
        f = sp.prod(f)
        out = [q for q, _ in sp.factor_list(sp.discriminant(f, t))[1]] if sp.degree(f, t) > 1 else []
        for z in sp.roots(sp.Poly(f, t)) if A.rows <= 4 else ():       # the number of eigenvectors may change as well
            if z.is_polynomial(*A.free_symbols):
                out += [q for q in smaller(A - z * sp.eye(A.rows)) if q not in out and -q not in out]
        return out
    return []


def of_constants(p, v):
    """What must not be zero for the constants of a general solution to stay independent."""
    from .types.ode import branches, of_branches
    if p.type != 'ode':
        return []
    b, d = branches(v)[0], p.data
    C = of_branches([b])
    if len(C) != d['n'] or d['n'] > 3 or len(C) < 2:
        return []
    J = sp.Matrix(d['n'], d['n'], lambda i, j: sp.diff(b, C[j], d['x'], i))
    W = sp.factor(sp.simplify(J.det()))
    out = []
    for q in sp.Mul.make_args(W):
        q = q.as_base_exp()[0]
        if q.free_symbols and q.free_symbols <= set(p.letters):
            out += [z for z, _ in sp.factor_list(q)[1]]
    return out


def _zero(g):
    s = sorted(g.free_symbols, key=str)[0]
    z = sp.solve(g, s)
    return {s: z[0]} if z else {}


def text_of(p, s, z):
    from .reader import split_conditions
    body, words = split_conditions(p.text)
    return '%s for %s%s=%s' % (body, words + ', ' if words else '', s, str(z).replace('**', '^'))


def special(p, a):
    """[dict(need: the condition in LaTeX, when: 'a = b' in LaTeX, text: the problem for that case or '')]"""
    own = set(p.letters)
    d = p.data
    if p.type in ('transform', 'ilaplace'):
        own -= {d.get('s')}
    if not own or p.type in ('plot', 'shaded', 'map', 'taylor', 'factor', 'expand', 'converges', 'fourierseries', 'powerseries', 'approx', 'series2', 'fouriervalue', 'diffs', 'domains', 'monotone'):
        return []
    v = a.value
    parts = list(v) if isinstance(v, sp.MatrixBase) else [z for z in sp.preorder_traversal(v) if isinstance(z, sp.Expr)][:1] if not isinstance(v, (tuple, sp.Tuple)) else []
    if isinstance(v, (sp.FiniteSet, sp.Tuple)):
        parts = [z for t in v.args for z in (t.args if isinstance(t, sp.Tuple) else [t]) if isinstance(z, sp.Expr)]
    if p.type == 'inequality':
        from .inequality import parts as ends
        parts = [z for i in ends(v)[0] for z in i[:2] if z.is_finite is not False]
    gs = []
    for e in parts:
        gs += [g for g in vanishing(to_sympy(e), own) if g not in gs and -g not in gs]
    given = [e for k in ('f', 'F', 'f0', 'eq', 'e') for e in [d.get(k)] if isinstance(e, sp.Expr)] + [e for e in d.get('eqs', []) if isinstance(e, sp.Expr)]
    if p.type == 'inequality':
        given = [f for f, _ in d['rels']]
    if p.type == 'matrix':
        given = list(d['A'])
        gs += [g for g in of_matrix(p) if g not in gs and -g not in gs]
    if p.type == 'solve' and len(d.get('xs', [])) == len(d['eqs']) and all(sp.diff(e, x, y) == 0 for e in d['eqs'] for x in d['xs'] for y in d['xs']):
        M = sp.Matrix([[sp.diff(e, x) for x in d['xs']] for e in d['eqs']])
        gs += [g for g, _ in sp.factor_list(sp.factor(M.det()))[1] if g not in gs and -g not in gs]
    gs += [g for g in of_constants(p, v) if g not in gs and -g not in gs]
    if p.type == 'simplify':                                 # a common factor was cancelled: the original has no value there
        new = vanishing(to_sympy(v), own)
        gs = [g for g in vanishing(to_sympy(d['e']), own) + [f for q in d.get('gone', ()) for f, _ in sp.factor_list(q)[1]] if sp.simplify(sp.Mul(*new).subs(_zero(g))) != 0] if not v.has(sp.nan) else []
        given = []
    theirs = [g for e in given for g in vanishing(to_sympy(e), own)]
    tests = [strictly(c) for c in p.conditions + p.assumed + list(a.conditions)]
    out = []
    for g in gs:
        if not g.free_symbols or not g.free_symbols <= own or any(sp.simplify(g - h) == 0 or sp.simplify(g + h) == 0 for h in theirs):
            continue
        hit = None
        for s in sorted(g.free_symbols, key=lambda s: (s.is_integer is True, str(s))):
            plain = sp.Dummy('s', real=True)
            try:
                zs = [z for z in sp.solve(g.subs(s, plain), plain) if not z.has(sp.I, sp.LambertW)]
            except Exception:
                continue
            for z in sorted(zs, key=lambda z: (z.count_ops(), z.could_extract_minus_sign(), str(z))):
                if _possible(s, z, own, tests) and (hit is None or z.count_ops() < hit[1].count_ops()):
                    hit = (s, z)
        if hit:
            s, z = hit
            simple = z.is_number or z.is_Symbol or g.is_polynomial()
            need = sp.Ne(s, z, evaluate=False) if simple and not g.has(sp.sin, sp.cos) else sp.Ne(g, 0, evaluate=False)
            tex = lambda e: sp.latex(e, ln_notation=True)
            if not any(o['need'] == tex(need) for o in out):
                out.append(dict(need=tex(need), when='%s = %s' % (tex(s), tex(z)), text='' if p.type == 'simplify' else text_of(p, s, z)))
    return out[:4]


def strictly(c):
    """The condition as a test in which 1 < 1.0000000000001 counts as equal."""
    if isinstance(c, (sp.StrictLessThan, sp.StrictGreaterThan)):
        try:
            c = sp.Gt(c.gts - c.lts, sp.Rational(1, 10**12), evaluate=False)
        except Exception:
            pass
    try:
        return cond(c)
    except CannotEvaluate:
        return lambda v: True


def _possible(s, z, own, tests):
    """Can s take the value z under the problem's conditions?"""
    rng = random.Random(3)
    for v in wide(sorted(own - {s}, key=str), [], rng, 12) if own - {s} else [{}]:
        try:
            w = complex(sp.N(z.subs(v)))
            if abs(w.imag) > 1e-12 or not math.isfinite(w.real) or s.is_positive and w.real <= 0:
                continue
            if s.is_integer and abs(w.real - round(w.real)) > 1e-9:
                continue
            n = {**num(v), s: mp.mpmathify(sp.N(z.subs(v), 30))}
            missing = {}
            if all(t({**missing, **n}) for t in tests):
                return True
        except FAIL + (KeyError,):
            continue
    return False


def outside(p, a):
    """The opposite of a single condition on the letters, when the problem may have another value there: [dict(when, text)]."""
    if p.type == 'inequality':
        from .inequality import others
        return others(p, a) if p.letters else []
    if p.type == 'extrema':
        from .extrema import value, work
        from .inequality import others
        return others(p, a, [(value(r), C) for r, _, C in work(p)]) if p.letters else []
    out = []
    for c in a.conditions:
        if isinstance(c, sp.core.relational.Relational) and c.free_symbols and c.free_symbols <= set(p.letters) and p.type == 'integral' and c not in p.conditions + p.assumed:
            n = c.negated
            if c.rel_op == '!=':
                s, z = (c.lhs, c.rhs) if c.lhs.is_Symbol else (c.rhs, c.lhs)
                if s.is_Symbol:
                    out.append(dict(when=sp.latex(sp.Eq(s, z, evaluate=False)), text=text_of(p, s, z)))
            elif n.has(sp.Abs) is False:
                from .reader import split_conditions
                body, words = split_conditions(p.text)
                out.append(dict(when=sp.latex(n), text='%s for %s%s' % (body, words + ', ' if words else '', str(n).replace('**', '^'))))
    return out[:2]

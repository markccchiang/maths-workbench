"""Where a function increases and where it decreases:   monotone(x^3 - 3*x, x)   monotone(x/(x - 2))   monotone(x + sin(x), x)

The answer lists the open intervals on which f increases, those on which it decreases, and any on which it is constant.
The sign of f' can change only where f' = 0, where f' has no value, and at the ends of the domain of f. Between two such
points f' keeps one sign, so one value there decides. Two neighbouring intervals on which f goes the same way are joined
when f has a value at the point between them and keeps going that way through it, as it does where it is continuous:
x^3 increases on the whole line, though f'(0) = 0, and so does x + sign x, which jumps up at 0. They are kept apart where
f has no value: 1/x decreases on (-oo, 0) and on (0, oo), but not on the two together.

When the points repeat (f' = 1 + cos x is 0 at pi + 2 pi k), one period is worked out and the intervals are given for
every whole number k. With letters, as in monotone(2^(1/(x - a)), x), the points are put in order for values of the
letters that meet the conditions; if the order changes with the values, the problem is not answered.

The check tries f itself, not f': at many points along each interval the values must rise (or fall) one after another,
every point of the domain off those points must lie in one of the intervals, and two intervals that go the same way
must not meet at a point that f goes through the same way. The second check is the sign of f', worked out numerically, along each.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..inequality import Member, NotThisKind, Truth, edges, solve, words, zeros
from ..latex import Bad
from ..numeric import build
from ..problem import Answer, Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..roots import FAIL, counter, new_counter
from ..sample import values
from ..worked import L, node
from .integral import _commas, _conditions

USE = 'please type monotone(f, x): where f increases and where it decreases, as in monotone(x^3 - 3*x, x)'
KINDS = ('increases', 'decreases', 'constant')
EVERY = sp.Symbol('k', integer=True)


def read(t):
    body, words_ = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*monotone\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[1])
    if len(P) not in (1, 2):
        raise Bad(USE)
    plain.DIVISORS.clear()
    f = plain.read(P[0])
    cs, whole = _conditions(words_)
    if len(P) == 2:
        x = plain.read(P[1])
        if not x.is_Symbol:
            raise Bad(USE)
    else:
        names = f.free_symbols - {c.lhs for c in cs if isinstance(c, sp.Eq)}
        if len(names) != 1:
            raise Bad('please say which letter is the variable, as in monotone(x^2 - a*x, x)')
        x, = names
    if x not in f.free_symbols:
        raise Bad('the function does not change with %s, so it neither increases nor decreases' % x)
    gone = plain.divisors([x], [f])
    new, assumed, _ = settle([f] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f = f.xreplace(S)
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs if x not in c.free_symbols]
    letters = [new[k] for k in sorted(new, key=str) if new[k] != X]
    p = Problem('monotone', t, dict(f=f, x=X, gone=[g.xreplace(S) for g in gone]), letters, fix, assumed)
    if letters:
        envs = []
        for k in range(3):
            v = values(letters, fix + assumed, random.Random(2 + k), whole={s for s in letters if s.is_integer})
            if v is None:
                raise Bad('the conditions on the letters cannot be met')
            envs.append({s: mp.mpf(int(z.p)) / int(z.q) for s, z in v.items()})
        p.data['env'], p.data['envs'] = envs[0], envs
    return p


def show(p):
    d = p.data
    return r'\text{where } f(%s) = %s \text{ increases and decreases}' % (L(d['x']), L(d['f']))


# --- the table of signs

def derivative(f, x):
    g = sp.diff(f, x)
    g = g.replace(lambda e: isinstance(e, sp.DiracDelta), lambda e: sp.S.Zero)     # sign(x)' is 0 away from x = 0
    g = g.replace(lambda e: e.is_Pow and isinstance(e.base, sp.sign) and e.exp.is_even, lambda e: sp.S.One)   # and sign(x)^2 is 1
    try:
        with limit(8):
            h = sp.factor(sp.simplify(g))
            return h if sp.count_ops(h) <= sp.count_ops(g) and not h.has(sp.Piecewise) else g
    except (TimeUp, sp.PolynomialError, NotImplementedError, TypeError, ValueError):
        return g


def num(e, env, dps=40):
    with mp.workdps(dps):
        z = mp.mpmathify(build(sp.sympify(e))(dict(env or {})))
        return z


class Fn:
    """f or f' as a function of one number, with the letters' values."""

    def __init__(self, e, x):
        self.F, self.x = build(e), x

    def __call__(self, env, t):
        try:
            with mp.workdps(max(40, mp.mp.dps)):
                z = mp.mpmathify(self.F({**env, self.x: t}))
        except FAIL:
            return None
        if not mp.isfinite(z) or abs(mp.im(z)) > mp.mpf('1e-20') * (1 + abs(z)):
            return None
        return mp.re(z)


def table(p):
    """{D, fp, points: [(z, why)], period, pieces: [(a, b, t, kind)], joined: [(z, kind)], value}; cached on p.data."""
    d = p.data
    if '_table' in d:
        if isinstance(d['_table'], Exception):
            raise d['_table']
        return d['_table']
    try:
        d['_table'] = _table(p)
    except (NotThisKind, TimeUp) as e:
        d['_table'] = e
        raise
    return d['_table']


def _table(p):
    d = p.data
    f, x, letters, env = d['f'], d['x'], p.letters, d.get('env') or {}
    kinks = [z for q in f.atoms(sp.Abs, sp.sign) if q.args[0].has(x) for z in zeros(q.args[0], x, letters, env or None)]
    if kinks and letters:
        raise NotThisKind('|u| or sign u with letters')
    D = solve([(unsigned(f, x), 'real')], x, letters, env or None)['value']
    fp = derivative(f, x)
    pts = []                                                   # (point, why)

    def add(Z, why):
        for z in Z:
            z = sp.nsimplify(z) if isinstance(z, sp.Float) else z
            if not any(sp.simplify(z - q) == 0 for q, _ in pts):
                pts.append((z, why))
    period = None
    if isinstance(D, sp.Tuple):                                # a domain that repeats, as for tan x
        D0, period = D
        add([z + period * EVERY for z in D0.boundary], 'end')
    else:
        add(D.boundary if D != sp.S.Reals else [], 'end')
    top = sp.numer(sp.together(fp))
    if kinks:                                                  # |x| and sign x: f' may jump there; between them each is +- what is inside
        add(kinks, 'none')
        add(regional(top, x, kinks), 'zero')
    else:
        add(zeros(top, x, letters, env or None), 'zero')
    add([z for z, _ in edges(unsigned(fp, x), x, letters, env or None)], 'none')
    for g in d['gone']:
        add(zeros(g, x, letters, env or None), 'end')
    fams = [(z, w, counter(z, set(letters) | {x})) for z, w in pts]
    if any(c is not None for _, _, c in fams):
        return periodic(p, D, fp, fams)
    if period is not None:
        raise NotThisKind('a repeating domain with points that do not repeat')
    return straight(p, D, fp, [(z, w) for z, w, _ in fams])


def unsigned(e, x):
    """sign u has a value everywhere: left out (as 1) for the domain and the edges, unless it is inside a part that needs something."""
    if not e.has(sp.sign):
        return e
    from .domain import needs
    N = needs(e.replace(lambda q: isinstance(q, sp.sign), lambda q: sp.S.One), x)
    for t in sp.preorder_traversal(e):
        if not isinstance(t, (sp.Add, sp.Mul, sp.sign, sp.Abs, sp.Symbol, sp.Number)) and not (t.is_Pow and t.exp.is_Integer and t.exp > 0) and any(isinstance(q, sp.sign) for q in sp.preorder_traversal(t)) and t.has(x):
            if not (t.is_Pow and not t.base.has(sp.sign)):
                raise NotThisKind('sign inside a function')
    if N is None:
        raise NotThisKind('a function the solver does not know the domain of')
    return e.replace(lambda q: isinstance(q, sp.sign), lambda q: sp.S.One)


def regional(g, x, kinks):
    """The zeros of g with |u| and sign u in it: between two points where some u is 0, each |u| is u or -u and sign u is 1 or -1."""
    K = sorted({mp.re(num(z, {})): z for z in kinks}.items())
    ends = [mp.mpf('-inf')] + [v for v, _ in K] + [mp.mpf('inf')]
    out = []
    for A, B in zip(ends, ends[1:]):
        t = nice(A, B)
        sub = {}
        for q in g.atoms(sp.Abs, sp.sign):
            if q.args[0].has(x):
                s = mp.sign(mp.re(num(q.args[0], {x: t})))
                sub[q] = s * q.args[0] if isinstance(q, sp.Abs) else sp.Integer(int(s))
        h = sp.simplify(g.xreplace(sub))
        if h == 0:
            continue                                           # f' = 0 all along: f is constant there
        for z in zeros(h, x):
            v = mp.re(num(z, {}))
            if A < v < B:
                out.append(z)
    return out


def order(p, P):
    """The points from left to right; the same order for every set of values of the letters, or NotThisKind."""
    envs = p.data.get('envs') or [p.data.get('env') or {}]
    first = None
    for env in envs:
        vals = [mp.re(num(z, env)) for z, _ in P]
        if any(not mp.isfinite(v) for v in vals):
            raise NotThisKind('a point is not a number')
        idx = sorted(range(len(P)), key=lambda i: vals[i])
        if any(abs(vals[idx[i]] - vals[idx[i + 1]]) < mp.mpf('1e-25') for i in range(len(idx) - 1)):
            raise NotThisKind('two points meet')
        if first is None:
            first = idx
        elif idx != first:
            raise NotThisKind('the order of the points depends on the letters')
    return [P[i] for i in first]


def nice(a, b):
    """A simple number between a and b (numbers), for the table of signs."""
    if not mp.isfinite(a) and not mp.isfinite(b):
        return mp.mpf(0)
    if not mp.isfinite(a):
        return mp.floor(b) - 1
    if not mp.isfinite(b):
        return mp.ceil(a) + 1 if mp.ceil(a) + 1 - a > 0 else a + 1
    for den in (1, 2, 4, 10, 100):
        lo, hi = mp.floor(a * den) + 1, mp.ceil(b * den) - 1
        if lo <= hi:
            mid = mp.nint((a + b) / 2 * den)
            c = min(max(mid, lo), hi)
            return c / den
    return (a + b) / 2


def kind_of(G, env, a, b, t):
    """increases, decreases or constant, by the sign of f' at t (and more points if f'(t) is 0); None if f' has no value."""
    v = G(env, t)
    if v is None:
        return None
    if abs(v) > mp.mpf('1e-25'):
        return 'increases' if v > 0 else 'decreases'
    A = a if mp.isfinite(a) else (b - 50 if mp.isfinite(b) else mp.mpf(-50))
    B = b if mp.isfinite(b) else A + 50
    rng = random.Random(3)
    S = [G(env, A + (B - A) * mp.mpf(rng.uniform(.01, .99))) for _ in range(12)]
    S = [s for s in S if s is not None and abs(s) > mp.mpf('1e-25')]
    if not S:
        return 'constant'
    if all(s > 0 for s in S) or all(s < 0 for s in S):
        return 'increases' if S[0] > 0 else 'decreases'
    raise NotThisKind('the sign of the derivative changes at a point not found')


def continuous(F, env, z, D=None):
    """Has f a value at z and near it on both sides, close to f(z)?"""
    with mp.workdps(60):                                        # z - 1e-18 must not round to z
        return _continuous(F, env, mp.mpf(z))


def _continuous(F, env, z):
    v = F(env, z)
    if v is None:
        return False
    for s in (1, -1):                  # the gaps keep shrinking as h does (as h^(1/5) for a fifth root); across a jump they stay
        gaps = []
        for h in ('1e-6', '1e-10', '1e-14', '1e-18', '1e-22', '1e-26'):
            w = F(env, z + s * mp.mpf(h) * (1 + abs(z)))
            if w is None:
                return False
            gaps.append(abs(w - v))
        if gaps[-1] > mp.mpf('1e-3') * (1 + abs(v)) or any(a > mp.mpf('1e-32') * (1 + abs(v)) and b > a / mp.mpf('1.5') for a, b in zip(gaps, gaps[1:])):
            return False
    return True


def through(F, env, z, kind):
    """Does f, which goes the same way on both sides of z, keep going that way through z? It needs a value at z, between
    those just left and right of it (x + sign x jumps up at 0 and still increases); a constant one must be continuous."""
    if kind == 'constant':
        return continuous(F, env, z)
    with mp.workdps(60):
        return _through(F, env, mp.mpf(z), kind)


def _through(F, env, z, kind):
    v = F(env, z)
    if v is None:
        return False
    for h in ('1e-4', '1e-6', '1e-8', '1e-10'):              # f is monotone on each side; much closer, x + sin x at pi moves by h^3/6
        h = mp.mpf(h) * (1 + abs(z))
        lo, hi = F(env, z - h), F(env, z + h)
        if lo is None or hi is None:
            return False
        if kind == 'decreases':
            lo, hi = hi, lo
        if not lo < v < hi:
            return False
    return True


def straight(p, D, fp, P):
    d = p.data
    x, env = d['x'], d.get('env') or {}
    P = order(p, P)
    ends = [-sp.oo] + [z for z, _ in P] + [sp.oo]
    F, G = Fn(d['f'], x), Fn(fp, x)
    inD = Member(D, env)
    pieces = []
    for a, b in zip(ends, ends[1:]):
        A, B = (mp.mpf('-inf') if a == -sp.oo else mp.re(num(a, env))), (mp.mpf('inf') if b == sp.oo else mp.re(num(b, env)))
        t = nice(A, B)
        if not inD(t) or F(env, t) is None:
            continue
        k = kind_of(G, env, A, B, t)
        if k is None:
            continue
        pieces.append([a, b, t, k])
    out, joined = [], []
    for q in pieces:
        if out and out[-1][1] == q[0] and out[-1][3] == q[3] and through(F, env, mp.re(num(q[0], env)), q[3]):
            joined.append((q[0], q[3]))
            out[-1] = [out[-1][0], q[1], None, q[3]]
        else:
            out.append(list(q))
    value = sp.Tuple(*[sp.Tuple(*[sp.Tuple(a, b) for a, b, _, k in out if k == K]) for K in KINDS])
    return dict(D=D, fp=fp, points=P, period=None, pieces=pieces, joined=joined, value=value)


def periodic(p, D, fp, fams):
    """Points that repeat: one period worked out, the intervals given for every whole number k."""
    d = p.data
    x, env = d['x'], d.get('env') or {}
    if p.letters:
        raise NotThisKind('repeating points with letters')
    if any(c is None for _, _, c in fams):
        raise NotThisKind('points that repeat and points that do not')
    steps = []
    for z, _, c in fams:
        s = sp.simplify(z.subs(c, 1) - z.subs(c, 0))
        if not s.is_number or s == 0:
            raise NotThisKind('a step that is not a number')
        steps.append(abs(s))
    try:
        with limit(10):
            own = sp.periodicity(fp, x)                        # cos x is 0 every pi, but its sign repeats every 2 pi
    except (TimeUp, NotImplementedError, TypeError, ValueError):
        own = None
    if own is None or not own.is_number:
        raise NotThisKind('the derivative does not repeat')
    steps.append(abs(own))
    T = max(steps, key=lambda s: float(s))
    if isinstance(D, sp.Tuple):
        T = max([T, D[1]], key=lambda s: float(s))
    for s in steps + ([D[1]] if isinstance(D, sp.Tuple) else []):
        r = sp.nsimplify(T / s)
        if not (r.is_Integer and r > 0):
            raise NotThisKind('periods that do not fit together')
    F, G = Fn(d['f'], x), Fn(fp, x)
    inD = Member(D, env)
    rng = random.Random(5)
    probe = [mp.mpf(rng.uniform(-10, 10)) for _ in range(300)]
    sgn = lambda t: (inD(t), None if G(env, t) is None else mp.sign(G(env, t)) if abs(G(env, t)) > mp.mpf('1e-20') else 0)
    vals = sorted(float(z.subs(c, k)) for z, _, c in fams for k in range(-30, 31))
    near = lambda v: any(abs(v - w) < 1e-9 for w in vals)
    for m in (6, 4, 3, 2):                                     # the sign may repeat sooner than SymPy says (1/cos^2 x: every pi)
        if all(near(v + float(T / m)) for v in vals if abs(v) < 20) and all(sgn(t) == sgn(t + mp.mpf(float(T / m))) for t in probe):
            T = T / m
            break
    Tn = float(T)
    base = []                                                  # the points in one period [c, c + T)
    for z, w, c in fams:
        for k in range(-40, 41):
            q = sp.simplify(z.subs(c, k))
            base.append((q, w, float(q)))
    c0 = min(v for _, _, v in base if v >= 0) if any(v >= 0 for _, _, v in base) else 0
    one = sorted({round(v, 12): (q, w, v) for q, w, v in base if c0 - 1e-12 <= v < c0 + Tn - 1e-12}.values(), key=lambda e: e[2])
    ends = [q for q, _, _ in one] + [one[0][0] + T]
    pieces = []
    for a, b in zip(ends, ends[1:]):
        A, B = mp.re(num(a, env)), mp.re(num(b, env))
        t = nice(A, B)
        if not inD(t) or F(env, t) is None:
            continue
        k = kind_of(G, env, A, B, t)
        if k is not None:
            pieces.append([a, b, t, k])
    if not pieces:
        raise NotThisKind('no interval where the function has a value')
    out, joined = [], []
    for q in pieces:
        if out and out[-1][1] == q[0] and out[-1][3] == q[3] and through(F, env, mp.re(num(q[0], env)), q[3]):
            joined.append((q[0], q[3]))
            out[-1] = [out[-1][0], q[1], None, q[3]]
        else:
            out.append(list(q))
    first, last = out[0], out[-1]
    if len(out) > 1 and sp.simplify(last[1] - first[0] - T) == 0 and last[3] == first[3] and through(F, env, mp.re(num(first[0], env)), first[3]):
        joined.append((first[0], first[3]))
        out = [[last[0], first[1] + T, None, first[3]]] + out[1:-1]
    elif len(out) == 1 and sp.simplify(out[0][1] - out[0][0] - T) == 0 and through(F, env, mp.re(num(out[0][0], env)), out[0][3]):
        joined.append((out[0][0], out[0][3]))         # the same way all along: the whole line
        value = sp.Tuple(*[sp.Tuple(sp.Tuple(-sp.oo, sp.oo)) if K == out[0][3] else sp.Tuple() for K in KINDS])
        return dict(D=D, fp=fp, points=[(q, w) for q, w, _ in one], period=T, fams=fams, pieces=pieces, joined=joined, value=value, whole=True)
    shown = []
    for a, b, _, k in out:                                     # each interval moved by whole periods so that its middle is in (-T/2, T/2]
        mid = (float(a) + float(b)) / 2
        n = -int(mp.floor((mid + Tn / 2 - 1e-12) / Tn)) if not (-Tn / 2 < mid <= Tn / 2) else 0
        shown.append((sp.simplify(a + n * T), sp.simplify(b + n * T), k))
    value = sp.Tuple(*[sp.Tuple(*[sp.Tuple(a + T * EVERY, b + T * EVERY) for a, b, k in sorted(shown, key=lambda e: float(e[0])) if k == K]) for K in KINDS])
    return dict(D=D, fp=fp, points=[(q, w) for q, w, _ in one], period=T, fams=fams, pieces=pieces, joined=joined, value=value)


def find(p):
    with limit(40):
        return Answer(table(p)['value'], 'closed')


# --- the answer in words

def interval(a, b, tex=True):
    S = (lambda e: L(e)) if tex else (lambda e: str(e).replace('**', '^'))
    return '(%s, %s)' % (S(a), S(b))


def text(v, tex=True):
    out = []
    for K, I in zip(KINDS, v):
        if I:
            ivs = [interval(a, b, tex) for a, b in I]
            listed = ivs[0] if len(ivs) == 1 else ', '.join(ivs[:-1]) + (r' \text{ and } ' if tex else ' and ') + ivs[-1]
            word = {'increases': 'increases on', 'decreases': 'decreases on', 'constant': 'is constant on'}[K]
            out.append((r'\text{%s } %s' % (word, listed)) if tex else '%s %s' % (word, listed))
    if any(EVERY in sp.Tuple(*v).free_symbols for _ in [0]):
        out.append(r'\text{for every whole number } k' if tex else 'for every whole number k')
    return (r';\quad ' if tex else '; ').join(out) or (r'\text{no interval}' if tex else 'no interval')


# --- the steps

def steps(p, a):
    d = p.data
    try:
        with limit(30):
            T = table(p)
    except (TimeUp, NotThisKind) + FAIL:
        return []
    if T['value'] != a.value:
        return []
    x, f, fp = d['x'], d['f'], T['fp']
    rows = []
    D = T['D']
    if D == sp.S.Reals:
        rows.append(node('$f(%s) = %s$ has a value for every real $%s$' % (L(x), L(f), L(x))))
    else:
        rows.append(node('The domain of $f$ is $%s$' % words(D, x)))
    rows.append(node("$f'(%s) = %s$" % (L(x), L(fp))))
    rep = r', where $%s$ is any whole number' % L(EVERY) if T['period'] is not None else ''
    fams = T.get('fams')
    if fams:
        by = lambda w: [z.subs(c, EVERY) for z, ww, c in fams if ww == w]
    else:
        by = lambda w: [z for z, ww in T['points'] if ww == w]
    say = []
    if by('zero'):
        say.append("where $f'(%s) = 0$, at $%s = %s$" % (L(x), L(x), ',\\ '.join(L(z) for z in by('zero'))))
    if by('none'):
        say.append("where $f'$ has no value, at $%s = %s$" % (L(x), ',\\ '.join(L(z) for z in by('none'))))
    if by('end'):
        say.append("where the domain ends or breaks, at $%s = %s$" % (L(x), ',\\ '.join(L(z) for z in by('end'))))
    if say:
        rows.append(node("The sign of $f'$ can change only %s%s" % ('; '.join(say[:-1]) + ('; and ' if len(say) > 1 else '') + say[-1], rep)))
    else:
        rows.append(node("$f'$ is never $0$ and always has a value, so it keeps one sign"))
    lines = []
    for A, B, t, k in T['pieces']:
        if d.get('env'):
            lines.append(node('on $%s$: %s' % (interval(A, B), {'increases': "$f' > 0$, so $f$ increases", 'decreases': "$f' < 0$, so $f$ decreases", 'constant': "$f' = 0$, so $f$ is constant"}[k])))
            continue
        tt = sp.nsimplify(str(mp.nstr(t, 12)))
        try:
            v = sp.nsimplify(fp.subs(x, tt))
            shown = L(v) if sp.count_ops(v) < 12 else mp.nstr(Fn(fp, x)({}, t), 4)
        except Exception:
            shown = mp.nstr(Fn(fp, x)({}, t), 4)
        sign = {'increases': '> 0', 'decreases': '< 0', 'constant': '= 0'}[k]
        word = {'increases': 'increases', 'decreases': 'decreases', 'constant': 'is constant'}[k]
        lines.append(node("on $%s$: $f'(%s) = %s%s$, so $f$ %s" % (interval(A, B), L(tt), shown, '' if k == 'constant' else ' ' + sign, word)))
    rows.append(node("Between those points $f'$ keeps one sign, so one value in each interval decides%s" % (' (one period is shown)' if T['period'] is not None else ''), lines))
    for z, k in T['joined']:
        rows.append(node('At $%s = %s$ the function has a value, and it %s on both sides and through that point, so the two intervals are one' % (L(x), L(z), k)))
    if T.get('whole'):
        rows.append(node('So $f$ %s on the whole line, $(-\\infty, \\infty)$' % next(K for K, I in zip(KINDS, a.value) if I)))
    else:
        parts = []
        for K, I in zip(KINDS, a.value):
            if I:
                ivs = ['$%s$' % interval(u, v) for u, v in I]
                parts.append('%s on %s' % ({'constant': 'is constant'}.get(K, K), ivs[0] if len(ivs) == 1 else ', '.join(ivs[:-1]) + ' and ' + ivs[-1]))
        said = parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ', and ' + parts[-1]
        rows.append(node('So $f$ %s%s' % (said, rep)))
    return rows


# --- the check

def instances(v, ks=(-2, 0, 1, 3)):
    """[(kind, a, b)] as numbers, with k = -2, 0, 1, 3 (or ks) for intervals that repeat."""
    out = []
    for K, I in zip(KINDS, v):
        for a, b in I:
            ks_ = ks if (sp.Tuple(a, b).free_symbols & {EVERY}) else (None,)
            for k in ks_:
                s = {EVERY: k} if k is not None else {}
                out.append((K, sp.sympify(a).subs(s), sp.sympify(b).subs(s)))
    return out


class Checker:
    def __init__(self, p, seed=7, seconds=20):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def envs(self):
        return self.p.data.get('envs') or [{}]

    def along(self, A, B, n):
        """n points in (A, B), sorted, many close to the ends."""
        lo = A if mp.isfinite(A) else (B - 80 if mp.isfinite(B) else mp.mpf(-80))
        hi = B if mp.isfinite(B) else lo + 160
        w = hi - lo
        P = [lo + w * mp.mpf(self.rng.uniform(0, 1)) for _ in range(n)]
        for h in ('1e-6', '1e-3', '1e-2'):
            if mp.isfinite(A):
                P.append(A + w * mp.mpf(h))
            if mp.isfinite(B):
                P.append(B - w * mp.mpf(h))
        return sorted(q for q in P if lo < q < hi)

    def check(self, ans, quick=False):
        self.answer = ans.value
        d = self.p.data
        x = d['x']
        F = Fn(d['f'], x)
        try:
            with limit(self.seconds):
                for env in self.envs():
                    I = []
                    for K, a, b in instances(ans.value):
                        A, B = mp.re(num(a, env)), mp.re(num(b, env))
                        if not A < B:
                            return Verdict('wrong', 'the interval %s is empty' % interval(a, b, False))
                        I.append((K, A, B))
                        P = self.along(A, B, 60 if quick else 200)
                        V = [F(env, t) for t in P]
                        for t, v in zip(P, V):
                            if v is None:
                                return Verdict('wrong', 'at %s = %s, in %s, the function has no value' % (x, mp.nstr(t, 8), interval(a, b, False)))
                        for (s, v), (t, w) in zip(zip(P, V), zip(P[1:], V[1:])):
                            tol = mp.mpf('1e-25') * (1 + abs(v))
                            if K == 'increases' and w <= v - tol or K == 'decreases' and w >= v + tol or K == 'constant' and abs(w - v) > mp.mpf('1e-15') * (1 + abs(v)):
                                return Verdict('wrong', 'f(%s) = %s and f(%s) = %s, so f does not %s on %s' % (mp.nstr(s, 8), mp.nstr(v, 8), mp.nstr(t, 8), mp.nstr(w, 8),
                                                                                                           {'increases': 'increase', 'decreases': 'decrease', 'constant': 'stay the same'}[K], interval(a, b, False)))
                    for K, A, B in I:                          # two that go the same way may not meet where f is continuous
                        for K2, A2, B2 in I:
                            if K == K2 and B == A2 and mp.isfinite(B) and through(F, env, B, K):
                                return Verdict('wrong', 'f %s on both sides of %s = %s and through it, so the two intervals are one' % (K, x, mp.nstr(B, 8)))
                    I = [(K, mp.re(num(a, env)), mp.re(num(b, env))) for K, a, b in instances(ans.value, range(-70, 71))]
                    T = Truth([(unsigned(d['f'], x), 'real')], x, env, d['gone'])
                    tries = [mp.mpf(self.rng.uniform(-8, 8)) for _ in range(300 if quick else 1500)] + [mp.mpf(self.rng.uniform(-200, 200)) for _ in range(100)]
                    for t in tries:
                        if not T(t, '1e-22') or not all(T(t + s, '1e-22') for s in (mp.mpf('1e-6'), mp.mpf('-1e-6'))):
                            continue
                        if not any(A < t < B for _, A, B in I):
                            return Verdict('wrong', 'at %s = %s the function has a value, but the answer has no interval there' % (x, mp.nstr(t, 8)))
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL + (NotThisKind,) as e:
            return Verdict('no', 'the answer could not be checked: %s' % e)
        return Verdict('yes', '', [])

    def confirm(self, verdict, seconds=10):
        """The sign of f', worked out numerically, along each interval."""
        d = self.p.data
        x = d['x']
        F = Fn(d['f'], x)
        try:
            with limit(seconds):
                for env in self.envs():
                    for K, a, b in instances(self.answer):
                        A, B = mp.re(num(a, env)), mp.re(num(b, env))
                        for t in self.along(A, B, 40):
                            with mp.workdps(30):
                                g = mp.diff(lambda u: F(env, u), t)
                            s = mp.mpf('1e-12') * (1 + abs(t))
                            if K == 'increases' and g < -s or K == 'decreases' and g > s or K == 'constant' and abs(g) > s:
                                verdict.level, verdict.reason = 'no', "f' at %s = %s is %s, which does not fit" % (x, mp.nstr(t, 8), mp.nstr(g, 6))
                                return verdict
        except (TimeUp, TypeError, ValueError, ZeroDivisionError):
            return verdict
        verdict.level, verdict.second = 'twice', "the sign of f', worked out numerically, at many points of each interval"
        return verdict


def describe(p, a, v):
    out = dict(noun='intervals', found='Found', columns=['', ''])
    if a is not None:
        out['statement'] = r'%s:\quad %s' % (show(p), text(a.value))
        out['tex'], out['text'] = text(a.value), text(a.value, False)
    out['check'] = ('At many points along each interval, many of them close to its ends, the values of the function rise (or fall) one after '
                    'another; every other point of the domain was looked for in an interval; and no two intervals going the same way meet at a point the function goes through the same way.'
                    + (' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else ''))
    return out


TYPE = register(ProblemType('monotone', read, show, Checker, ['closed']))

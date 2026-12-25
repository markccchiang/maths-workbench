"""Check what worked steps say, for differential equations: each statement is read back from the LaTeX the reader sees and tested.

    check(problem, result) -> [(verdict, step text, reason)]      verdict 'right', 'wrong' or 'unread'

A statement is right only after a test: a general solution is put into the equation with random constants at several points, roots into
the characteristic equation, constants into the conditions, eigenvectors into the matrix, and so on. Statements of a kind not known here
are 'unread', never 'right'. Steps that only say what is done next ("Try y = e^(rx)") make no statement and are left out.
The numbers are compared to 20 digits, so a test is strong evidence, not a proof.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .latex import Bad, read as latex, split_top

DIGITS = 30
FAR = mp.mpf(10)**-18


class Unread(Exception):
    """A formula that cannot be read back."""


# --- reading formulas back

def maths(t):
    return re.findall(r'\$([^$]+)\$', t)


def cells(s):
    m = re.fullmatch(r'\s*\\begin\{bmatrix\}(.*)\\end\{bmatrix\}\s*', s, re.S)
    if not m:
        raise Unread(s)
    return [q.strip() for row in m[1].split(r'\\') for q in row.split('&')]


def bmatrix(s):
    m = re.fullmatch(r'\s*\\begin\{bmatrix\}(.*)\\end\{bmatrix\}\s*', s, re.S)
    if not m:
        raise Unread(s)
    return sp.Matrix([[value(q) for q in row.split('&')] for row in m[1].split(r'\\')])


class Names:
    """The unknown functions of a problem, and how a formula of a step writes them."""

    def __init__(s, p):
        d = p.data
        s.p, s.x = p, d['x']
        if p.type == 'ode':
            s.fs, s.Y, s.eqs, s.ics = [d['f']], [d['Y']], [d['eq']], [(0, k, a, v) for k, a, v in d['ics']]
        else:
            s.fs, s.Y, s.eqs, s.ics = d['fs'], d['Y'], d['eqs'], d['ics']
        s.letters = {}
        s.order = [len(Y) - 1 for Y in s.Y]
        s.letters = s.choose(p)
        s.eqs = [sp.sympify(e).xreplace(s.letters) for e in s.eqs]
        s.ics = [(i, k, sp.sympify(a).xreplace(s.letters), sp.sympify(v).xreplace(s.letters)) for i, k, a, v in s.ics]

    def choose(s, p):
        """Values for the letters of the problem, such as a or w, that meet its conditions."""
        mine = {q for Y in s.Y for q in Y} | {s.x}
        L = sorted({q for e in list(s.eqs) + [v for *_, v in s.ics] + [a for *_, a, _ in s.ics] for q in sp.sympify(e).free_symbols} - mine, key=str)
        rng = random.Random(7)
        for _ in range(200):
            at = {q: sp.Rational(rng.randint(2, 40), rng.randint(3, 13)) for q in L}
            try:
                if all(bool(c.subs(at)) for c in p.conditions):
                    return at
            except TypeError:
                continue
        raise Unread('no values meet the conditions')

    def code(s, t):
        """LaTeX of a step with y'' written as the symbol y_8002, so that the reader takes it."""
        t = re.sub(r'(?<![\\A-Za-z])([A-Za-z])\{\\left\(\s*%s\s*\\right\)\}' % re.escape(str(s.x)), r'\1', t)
        for f, Y in zip(s.fs, s.Y):
            for k in range(len(Y) - 1, 0, -1):
                t = re.sub(r"(?<![\\A-Za-z{])%s%s(?!')" % (f, "'" * k), ' %s_{%s} ' % (f, re.sub(r'\D', '', str(Y[k]))), t)
        return t

    def read(s, t):
        if '\\begin{bmatrix}' in t:
            return sp.Matrix([[s.read(q) for q in row.split('&')] for row in re.fullmatch(r'\s*\\begin\{bmatrix\}(.*)\\end\{bmatrix\}\s*', t, re.S)[1].split(r'\\')])
        t = re.sub(r'(C_\{\d+\})\s*\\left\(', r'\1 \\cdot \\left(', t)
        e = value(s.code(t))
        own = {q.name: q for Y in s.Y for q in Y}
        own.update({f: Y[0] for f, Y in zip(s.fs, s.Y)})
        own[str(s.x)] = s.x
        for q in s.eqs:
            own.update({z.name: z for z in q.free_symbols if z.name not in own})
        e = e.xreplace({q: own[q.name] for q in e.free_symbols if q.name in own})
        L = {q.name: v for q, v in s.letters.items()}
        return e.xreplace({q: L[q.name] for q in e.free_symbols if q.name in L})


def value(t):
    t = t.strip()
    if '\\begin{bmatrix}' in t:
        return bmatrix(t)
    try:
        return latex(t)
    except (Bad, Exception) as e:
        raise Unread('%s  (%s)' % (t[:80], e))


def pairs(t):
    """a = b,\\ c = d  ->  [[a, b], [c, d]] as LaTeX."""
    out = []
    for part in re.split(r',\\ |,\\quad|\\quad', t):
        if part.strip():
            out.append([q.strip() for q in split_top(part)])
    return out


# --- numbers

def num(e, at):
    with mp.workdps(DIGITS):
        v = sp.N(e.subs(at) if at else e, DIGITS)
    if v.free_symbols:
        raise Unread('the letters %s are left' % ', '.join(sorted(map(str, v.free_symbols))))
    if v.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ZeroDivisionError
    return complex(v)


def near(a, b, size=1.0):
    return abs(a - b) <= 1e-12 * (1 + abs(size) + abs(a) + abs(b))


def points(s, rng, n=4):
    """Places x for tests: near the starting values if there are some, else from 0.3 to 2.3."""
    base = [float(a) for _, _, a, _ in s.ics if a.is_number] or [1.0]
    return [base[i % len(base)] + rng.uniform(.15, 1.3) for i in range(n)]


def constants(e):
    return sorted((q for q in e.free_symbols if re.fullmatch(r'C_?\d+', q.name)), key=lambda q: int(re.sub(r'\D', '', q.name)))


def solves(s, sol, seed, eqs=None, Ys=None):
    """sol = [expression for each unknown function] satisfies the equations at four places, for some values of its constants.
    (Some values: a formula with a root, such as sin(C + x^2/2) for y' = x sqrt(1 - y^2), holds only where the root has its sign.)"""
    rng = random.Random(seed)
    eqs, Ys = eqs or s.eqs, Ys or s.Y
    C = sorted({c for e in sol for c in constants(e)}, key=str)
    put = {q: sp.diff(e, s.x, k) for e, Y in zip(sol, Ys) for k, q in enumerate(Y)}
    R = [q.xreplace(put) for q in eqs]
    seen = 0
    for _ in range(12 if C else 1):
        at = {c: sp.Float(rng.choice((-1, 1)) * rng.uniform(.3, 2), 25) for c in C}
        good = 0
        for x in points(s, rng, 12):
            at[s.x] = sp.Float(x, 25)
            try:
                for q in R:
                    size = sum(abs(num(t, at)) for t in sp.Add.make_args(sp.expand(q)))
                    if abs(num(q, at)) > 1e-12 * (1 + size):
                        raise ArithmeticError
            except (ZeroDivisionError, TypeError, ValueError):
                continue
            except ArithmeticError:
                good = -1
                seen += 1
                break
            good += 1
            seen += 1
            if good == 4:
                return True
    if not seen:
        raise Unread('too few places where the solution has a value')
    return False


def same(a, b, x, seed=1, free=()):
    """Two expressions agree at random places (and random values of the letters in free)."""
    rng, good = random.Random(seed), 0
    for _ in range(12):
        at = {x: sp.Float(rng.uniform(.3, 2.3), 25), **{q: sp.Float(rng.uniform(.3, 1.7), 25) for q in free}}
        try:
            u, v = num(a, at), num(b, at)
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        if not near(u, v):
            return False
        good += 1
        if good == 4:
            return True
    raise Unread('too few places with a value')


def slope(s, e):
    """An equation solved for its highest derivative."""
    Y = s.Y[0]
    out = sp.solve(e, Y[-1])
    if len(out) != 1:
        raise Unread('cannot be solved for the derivative')
    return out[0]


def equivalent(s, e, seed=1):
    """A first-order equation e (in the symbols of s) says the same as the problem's."""
    Y = s.Y[0]
    rng, good = random.Random(seed), 0
    a, b = slope(s, e), slope(s, s.eqs[0])
    for _ in range(12):
        at = {s.x: sp.Float(rng.uniform(.3, 2.3), 25), **{q: sp.Float(rng.uniform(.2, .9), 25) for q in Y[:-1]}}
        at.update({q: sp.Float(rng.uniform(.3, 1.7), 25) for q in (a.free_symbols | b.free_symbols) - set(at)})
        try:
            if not near(num(a, at), num(b, at)):
                return False
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        good += 1
        if good == 4:
            return True
    raise Unread('too few places with a value')


def proportional(a, b, names, seed=1):
    """a = k b for a number k != 0, as functions of the letters in names."""
    rng, k = random.Random(seed), None
    for _ in range(10):
        at = {q: sp.Float(rng.uniform(.3, 1.7), 25) for q in names}
        try:
            u, v = num(a, at), num(b, at)
        except ZeroDivisionError:
            continue
        if abs(v) < 1e-20:
            if abs(u) > 1e-12:
                return False
            continue
        if k is None:
            k = u / v
        elif not near(u / v, k):
            return False
    return k is not None and abs(k) > 1e-12


# --- the statements

class Part:
    """One equation of a system, with one unknown function, solved on its own: it looks like a problem of type 'ode'."""

    def __init__(s, n, i, e):
        s.type, s.conditions, s.n0, s.i = 'ode', [], n, i
        s.data = dict(x=n.x, f=n.fs[i], Y=n.Y[i], eq=e, ics=[(k, a, v) for j, k, a, v in n.ics if j == i])


class Checker:
    def __init__(s, p, r):
        s.n, s.r = Names(p), r
        s.child = None
        s.general = None                  # the last general solution: [expression for each function]
        s.found = None                    # constants found from the conditions
        s.factor = None                   # (mu, mu Q) of the integrating factor
        s.separated = None                # (f(y), g(x)) of int f dy = int g dx
        s.matrix = None
        s.homogeneous = [sp.expand(e.xreplace({q: 0 for q in []})) for e in s.n.eqs]

    def conditions(s, t):
        """y(0) = 1,\\ y'(0) = 2  ->  {(function, derivative, place, value)}"""
        out = set()
        for side in pairs(t):
            m = re.fullmatch(r"([A-Za-z])('*)\((.*)\)", side[0].strip())
            if not m or m[1] not in s.n.fs or len(side) != 2:
                raise Unread(t)
            out.add((s.n.fs.index(m[1]), len(m[2]), num(s.n.read(m[3]), {}), num(s.n.read(side[1]), {})))
        return out

    def ics(s):
        return {(i, k, num(a, {}), num(v, {})) for i, k, a, v in s.n.ics}

    def meets(s, sol):
        try:
            return all(near(num(sp.diff(sol[i], s.n.x, k).subs(s.n.x, a), {}), num(v, {})) for i, k, a, v in s.n.ics)
        except (ZeroDivisionError, TypeError, ValueError):
            return False

    def answer(s):
        a = s.r.get('plain') or ''
        L = {q.name: v for q, v in s.n.letters.items()}
        from . import plain
        try:
            if s.n.p.type == 'odes':
                body = re.fullmatch(r'\s*[(\[](.*)[)\]]\s*', a)[1]
                out = [plain.read(q) for q in split_top(body, (',',))]
            else:
                out = [plain.read(a)]
        except Exception:
            raise Unread('the answer %s' % a)
        return [e.xreplace({q: s.n.x if q.name == str(s.n.x) else L[q.name] for q in e.free_symbols if q.name == str(s.n.x) or q.name in L}) for e in out]

    def functions(s, t):
        """y = E or x = E,\\ y = F  ->  [E, F] in the order of the unknowns."""
        P = pairs(t)
        got = {}
        for side in P:
            if len(side) < 2:
                raise Unread(t)
            name = re.sub(r'(\{\\left)?\(.*', '', side[0]).strip()
            got[name] = s.n.read(side[-1])
        if sorted(got) != sorted(s.n.fs):
            raise Unread('not every function: %s' % t)
        return [got[f] for f in s.n.fs]

    def step(s, t, depth):
        M, x = maths(t), s.n.x
        if s.n.p.type == 'odes' and (re.match(r'The equation \$[^$]*\$ holds no other unknown function', t) or t.startswith('Put $')):
            l, r = split_top(M[-1])[0], split_top(M[-1])[-1]
            e = s.n.read(l) - s.n.read(r)
            if t.startswith('Put $'):
                g = re.fullmatch(r'\s*([A-Za-z]) = (.*)', M[0])
                if not g or g[1] not in s.n.fs:
                    raise Unread(M[0])
                k = s.n.fs.index(g[1])
                put = {q: sp.diff(s.n.read(g[2]), x, j) for j, q in enumerate(s.n.Y[k])}
                own = [q.xreplace(put) for q in s.n.eqs if any(q.has(z) for z in s.n.Y[k])]
            else:
                own = list(s.n.eqs)
            mine = [i for i, Y in enumerate(s.n.Y) if e.has(*Y)]
            if len(mine) != 1 or not any(alike(e, q, s.n) for q in own if not any(q.has(*Y) for j, Y in enumerate(s.n.Y) if j != mine[0])):
                return False, 'not an equation of the system'
            sub = Checker.__new__(Checker)
            sub.__init__(Part(s.n, mine[0], e), {})
            s.child = sub
            s.parts = {**getattr(s, 'parts', {}), mine[0]: sub.n}
            return True, 'an equation of the system, with one unknown function'
        m = re.match(r'With \$([A-Za-z])\(([^)]*)\) = ([^$]*)\$ this gives: \$(.*)\$$', t)
        if m and s.n.p.type == 'odes':
            i = s.n.fs.index(m[1])
            sol = s.n.read(split_top(m[4])[-1])
            ok = near(num(sol.subs(x, s.n.read(m[2])), {}), num(s.n.read(m[3]), {})) and not constants(sol)
            part = getattr(s, 'parts', {}).get(i)
            if part is None:
                raise Unread('no equation for %s' % m[1])
            return ok and solves(part, [sol], t), 'solves its equation and meets the condition'
        if 'one branch for each sign' in t:
            sols = [s.functions(q) for q in re.split(r',\\quad ', M[0])]
            return all(solves(s.n, q, t) for q in sols) and distinct(sols, x), 'puts each branch into the equation'
        if t.startswith('General solution:') or re.match(r'Here \$[^$]*\$\. General solution:', t):
            sol = s.functions(M[-1])
            s.general, s.found = sol, None
            if not complete(s.n, sol):
                return False, 'not as many independent constants as the order'
            return solves(s.n, sol, t), 'puts the general solution into the equation, and its constants are independent'
        if t.startswith('Solve for $') and depth == 0 and s.n.p.type == 'ode':
            sols = [s.functions(q) for q in re.split(r',\\quad ', M[-1])]
            if any(not solves(s.n, q, t) for q in sols):
                return False, 'does not solve the equation'
            if len(sols) > 1 and not distinct(sols, x):
                return False, 'two branches are the same'
            if len(sols) == 1 and s.n.ics and not constants(sols[0][0]) and not s.meets(sols[0]):
                return False, 'the starting values are not met'
            if len(sols) == 1:
                s.general, s.found = sols[0], None
            return True, 'puts the solution into the equation'
        if t.startswith('So $') and depth == 0 and isinstance(s.n.p, Part):
            sol = s.functions(M[0])
            return solves(s.n, sol, t) and s.meets(sol), 'solves the equation and meets the condition'
        if t.startswith('So $') and depth == 0:
            sol = s.functions(M[0])
            if s.n.ics and constants(sp.Tuple(*sol)):
                return False, 'constants are left'
            ok = solves(s.n, sol, t) and all(same(u, v, x) for u, v in zip(sol, s.answer()))
            return ok, 'puts the solution into the equation and compares it with the answer'
        if t.startswith('Use the conditions'):
            if not s.general:
                raise Unread('no general solution before')
            if s.conditions(M[0]) != s.ics():
                return False, 'these are not the conditions of the problem'
            found = {}
            for a, b in pairs(M[-1]):
                found[s.n.read(a)] = s.n.read(b)
            s.found = found
            sol = [e.subs(found) for e in s.general]
            for i, k, a, v in s.n.ics:
                if not near(num(sp.diff(sol[i], x, k).subs(x, a), {}), num(v, {})):
                    return False, 'the condition %s%s(%s) = %s is not met' % (s.n.fs[i], "'" * k, a, v)
            return True, 'puts the constants into the general solution and the conditions'
        if (t.startswith('From $') or ' gives $' in t) and s.general and s.found is not None:
            m = re.match(r"(?:From )?\$([A-Za-z])('*)\(([^)]*)\) = ([^$]*)\$(?:: | gives )\$(.*)\$$", t)
            if not m:
                raise Unread(t)
            i, k = s.n.fs.index(m[1]), len(m[2])
            a, v = s.n.read(m[3]), s.n.read(m[4])
            if (i, k, num(a, {}), num(v, {})) not in s.ics():
                return False, 'not a condition of the problem'
            l, r = split_top(m[5])[0], split_top(m[5])[-1]
            said = s.n.read(l) - s.n.read(r)
            true = sp.diff(s.general[i], x, k).subs(x, a) - v
            C = constants(true) or constants(said)
            ok = (same(said, true, x, free=C) or same(said, -true, x, free=C)) if C else near(num(said, {}), 0) and near(num(true, {}), 0)
            return ok, 'the equation the condition gives'
        m = re.match(r'The equation \$([^$]*)\$ is ', t)
        if m and depth == 0 and s.n.p.type == 'ode' and '=' in m[1]:
            l, r = split_top(m[1])[0], split_top(m[1])[-1]
            return equivalent(s.n, s.n.read(l) - s.n.read(r)), 'the equation as written in the step'
        if 'The characteristic equation is' in t and depth == 0 and s.n.p.type == 'ode':
            return s.characteristic(M[-2], M[-1])
        own = depth == 0 and s.n.p.type == 'ode'
        if t.startswith('The condition gives $') and own:
            raise Unread('the constant of an integral')
        if t.startswith('This is a Bernoulli equation') and own:
            l, r = split_top(M[0])[0], split_top(M[0])[-1]
            if not equivalent(s.n, s.n.read(l) - s.n.read(r)):
                return False, 'the equation as written'
            s.bernoulli = s.n.read(split_top(M[1])[-1])
            return True, 'the equation as written'
        if t.startswith('Then $v\' = ') and own and getattr(s, 'bernoulli', None) is not None:
            v, Y = sp.Symbol('v'), s.n.Y[0]
            S = s.n.read(split_top(M[0])[-1])
            S = S.xreplace({q: v for q in S.free_symbols if q.name == 'v'})
            want = sp.diff(s.bernoulli, Y[0]) * slope(s.n, s.n.eqs[0])
            got = S.subs(v, s.bernoulli)
            return equal(want, got, [x, Y[0]]), "v' from the equation"
        if t.startswith('Its solution that meets the condition is $v = ') and own and getattr(s, 'bernoulli', None) is not None:
            V = s.n.read(split_top(M[0])[-1])
            Y = s.n.Y[0]
            eq = Y[1] - (sp.diff(s.bernoulli, Y[0]) * slope(s.n, s.n.eqs[0]))
            ok = all(near(num(V.subs(x, a), {}), num(s.bernoulli.subs(Y[0], val), {})) for _, k, a, val in s.n.ics if k == 0)
            return ok and solved_by(s.n, V, s.bernoulli), 'v meets the condition and the equation for v'
        if t.startswith('In the form') and own:
            return s.linear(M)
        if t.startswith('Integrate both sides:') and s.factor:
            l, r = split_top(M[0])
            I = s.n.read(r)
            C = constants(I)
            return same(sp.diff(I.subs({c: 0 for c in C}), x), s.factor[1], x), 'the derivative of the integral'
        if t.startswith('For the right side try $') and own:
            q = split_top(M[0])[-1]
            s.trial = s.n.read(q)
            return None, ''
        if t.startswith('Put it in: $') and getattr(s, 'trial', None) is not None:
            l, r = split_top(M[0])[0], split_top(M[0])[-1]
            Y = s.n.Y[0]
            e = s.n.eqs[0]
            put = e.xreplace({q: sp.diff(s.trial, x, k) for k, q in enumerate(Y)})
            g = -e.xreplace({q: 0 for q in Y})
            ok = any(sp.simplify(s.n.read(l) - k * (put + g)) == 0 and sp.simplify(s.n.read(r) - k * g) == 0 for k in (1, -1))
            return ok, 'the trial function put into the left side'
        if t.startswith('Compare the coefficients: $') and getattr(s, 'trial', None) is not None:
            found = {s.n.read(a): s.n.read(b) for a, b in pairs(M[0])}
            e = s.n.eqs[0]
            v = s.trial.subs(found)
            return solves(s.n, [v], t) and not (v.free_symbols & set(found)), 'the coefficients make the trial function a solution'
        if t.startswith('Put it into the system and match the terms') or t.startswith('They give the particular solution'):
            z = list(s.n.read(M[-1].split('=', 1)[1]))
            if s.n.p.type != 'odes' or len(z) != len(s.n.fs) or any(n > 1 for n in s.n.order):
                raise Unread('the particular solution')
            return solves(s.n, z, t), 'puts the particular solution into the system'
        if t.startswith('So one solution of the full equation is'):
            return solves(s.n, [s.n.read(split_top(M[-1])[-1])], t), 'puts it into the equation'
        if t.startswith('Two solutions without the right side are'):
            y1, y2 = (s.n.read(split_top(q)[-1]) for q in M[:2])
            W = s.n.read(split_top(M[2])[-1])
            E = [e.subs({q: 0 for q in []}) for e in s.n.eqs]
            homo = [sp.expand(e - e.xreplace({q: 0 for Y in s.n.Y for q in Y})) for e in s.n.eqs]
            ok = solves(s.n, [y1], t, homo) and solves(s.n, [y2], t, homo) and same(W, y1 * sp.diff(y2, x) - y2 * sp.diff(y1, x), x)
            return ok, 'both solve the equation without its right side, and the Wronskian'
        if t.startswith('Separate the variables:') and own and s.n.order[0] == 1:
            return s.separate(M[0])
        if t.startswith('Integrate: $') and s.separated and own:
            return s.integrated(M[0])
        if t.startswith('Write the system with a matrix') or t.startswith('Take the first derivatives as further unknowns'):
            return s.system(M)
        if t.startswith('The eigenvalues of'):
            return s.eigenvalues(M)
        if t.startswith('Diagonal product minus the other product') or t.startswith('Add up:'):
            if s.matrix is None:
                raise Unread('no matrix')
            lam = sp.Symbol('lambda')
            true = (lam * sp.eye(s.matrix.rows) - s.matrix).det()
            for side in split_top(M[-1]):
                q = s.n.read(side.replace('\\det', '').strip()) if side.strip() != '\\det' else true
                q = q.xreplace({v: lam for v in q.free_symbols if v.name == 'lambda'})
                if sp.expand(q - true) != 0:
                    return False, 'the determinant is not %s' % side.strip()
            return True, 'the determinant'
        if t.startswith('There is no further eigenvector') and getattr(s, 'chain', None):
            m = re.fullmatch(r'\s*\(A - \\lambda I\)v_\{(\d)\} = v(?:_\{(\d)\})?\s*', M[0])
            if not m or int(m[1]) != len(s.chain) + 1 or int(m[2] or 1) != len(s.chain):
                return False, 'the equation for the next vector'
            w = s.n.read(split_top(M[1])[-1])
            r = (s.matrix - s.eigen * sp.eye(s.matrix.rows)) * w - s.chain[-1]
            if any(abs(num(q, {})) > 1e-12 for q in r):
                return False, '(A - lambda I) v_k = v_(k-1)'
            s.chain.append(w)
            return s.gives(M[2]), 'the next vector, and the solution it gives solves z\' = A z'
        if re.match(r'For \$\\lambda = ', t):
            return s.eigenvector(t, M)
        if t.startswith('Solutions: $') and s.matrix is not None:
            return s.solutions(M[0])
        return None, ''

    # --- single equations

    def characteristic(s, poly, roots):
        e, x = s.n.eqs[0], s.n.x
        r = sp.Symbol('r')
        Y = s.n.Y[0]
        c = [sp.diff(e, q) for q in Y]
        if any(q.has(*Y) or q.has(x) for q in c):
            raise Unread('not constant coefficients')
        mine = sum(q * r**k for k, q in enumerate(c))
        said = s.n.read(split_top(poly)[0])
        said = said.xreplace({q: r for q in said.free_symbols if q.name == 'r'})
        if sp.expand(said * c[-1] - mine * sp.Poly(said, r).LC()) != 0:
            return False, 'the characteristic equation is not that of the equation'
        R = {}
        for part in re.split(r',\\ ', roots):
            m = re.fullmatch(r'\s*r = (.*?)(\\?\s*\(\\text\{twice\}\)|\\?\s*\((?:\\text\{)?(\d+)\\?\s*(?:\\text\{)?times\}\))?\s*', part)
            if not m:
                raise Unread(part)
            R[s.n.read(m[1])] = 2 if m[2] and 'twice' in m[2] else int(m[3]) if m[3] else 1
        if sum(R.values()) != sp.degree(mine, r):
            return False, 'the number of roots'
        for z, k in R.items():
            for j in range(k):
                if abs(num(sp.diff(mine, r, j).subs(r, z), {})) > 1e-12:
                    return False, 'r = %s is not a root %s' % (z, 'of that order' if j else '')
        return True, 'the characteristic equation and its roots'

    def linear(s, M):
        """In the form y' + Py = Q: P = A and Q = B, so the factor is mu = m and (mu y)' = mu Q = K."""
        f = s.n.fs[0]
        if M[0].strip() != "%s' + P%s = Q" % (f, f) or not M[4].startswith(r"\left(\mu %s\right)' = \mu Q = " % f) or not M[3].startswith(r'\mu = '):
            return False, 'the form'
        x, Y = s.n.x, s.n.Y[0]
        P, Q = (s.n.read(split_top(q)[-1]) for q in M[1:3])
        mu, K = s.n.read(split_top(M[3])[-1]), s.n.read(split_top(M[4])[-1])
        ok = equivalent(s.n, Y[1] + P * Y[0] - Q)
        if not ok:
            return False, 'P and Q do not give the equation'
        if not same(sp.diff(mu, x), P * mu, x):
            return False, 'the integrating factor'
        if not same(K, mu * Q, x):
            return False, 'mu Q'
        s.factor = (mu, K)
        return True, 'P, Q, the integrating factor and mu Q'

    def separate(s, t):
        m = re.fullmatch(r'\\int (.*)\\,d([a-z]) = \\int (.*)\\,d([a-z])\s*', t.strip())
        if not m or m[2] != s.n.fs[0] or m[4] != str(s.n.x):
            raise Unread(t)
        f, g = s.n.read(m[1]), s.n.read(m[3])
        Y = s.n.Y[0]
        s.separated = (f, g)
        return equivalent(s.n, f * Y[1] - g), 'f(y) y\' = g(x) is the equation'

    def integrated(s, t):
        l, r = split_top(t)[0], split_top(t)[-1]
        F, G = s.n.read(l), s.n.read(r)
        y, x = s.n.Y[0][0], s.n.x
        G = G.subs({c: 0 for c in G.free_symbols if c.name in ('C', 'C_1')})
        f, g = s.separated
        ok = same(sp.diff(F, y).subs(y, x), f.subs(y, x), x) and same(sp.diff(G, x), g, x)
        return ok, 'the derivatives of both sides'

    # --- systems

    def system(s, M):
        """z' = A z (+ b) with z = [...] and A = [...]."""
        if s.n.p.type != 'odes':
            raise Unread('not a system')
        z = cells(M[1].split('=', 1)[1])
        A = s.n.read(M[2].split('=', 1)[1])
        rhs = M[0].split('=', 1)[1]
        b = s.n.read(rhs[rhs.index('\\begin'):]) if '\\begin{bmatrix}' in rhs else sp.zeros(A.rows, 1)
        lead = rhs[:rhs.index('\\begin')] if '\\begin{bmatrix}' in rhs else ''
        if lead.replace(' ', '') not in ('', 'A\\mathbf{z}+') or not rhs.replace(' ', '').startswith('A\\mathbf{z}'):
            return False, 'the form z\' = A z + b'
        Zs = [s.n.read(q) for q in z]
        x = s.n.x
        A, b = (m.xreplace({q: x for q in m.free_symbols if q.name == str(x)}) for m in (A, b))
        nxt = {}
        top = sp.solve(s.n.eqs, [Y[-1] for Y in s.n.Y], dict=True)
        if len(top) != 1:
            raise Unread('the equations')
        top = top[0]
        for Y in s.n.Y:
            for k in range(len(Y) - 1):
                nxt[Y[k]] = Y[k + 1]
        if any(q not in nxt for q in Zs):
            raise Unread('the vector z')
        names = [q for Y in s.n.Y for q in Y]
        for i, q in enumerate(Zs):
            d = nxt[q]
            got = (A.row(i) * sp.Matrix(Zs))[0] + b[i]
            if not same(sp.expand(top.get(d, d) - got), sp.S.Zero, x, free=names):
                return False, 'row %d of the matrix' % (i + 1)
        s.matrix, s.Z = A, Zs
        return True, 'the matrix holds the equations'

    def eigenvalues(s, M):
        if s.matrix is None:
            raise Unread('no matrix')
        lam = sp.Symbol('lambda')
        fix = lambda e: s.n.read(e).xreplace({q: lam for q in s.n.read(e).free_symbols if q.name == 'lambda'}) if isinstance(e, str) else e.xreplace({q: lam for q in e.free_symbols if q.name == 'lambda'})
        sides = split_top(M[1])
        if sides[0].strip() != r'\det(\lambda I - A)':
            return False, 'the characteristic polynomial is not written as det(lambda I - A)'
        true = (lam * sp.eye(s.matrix.rows) - s.matrix).det()
        for q in sides[1:]:
            q = q.strip()
            if q == '0':
                continue
            if sp.expand(fix(q) - true) != 0:
                return False, 'det(lambda I - A) is not %s' % q
        if len(M) > 2 and split_top(M[2])[0].strip() not in ('\\lambda', ''):
            for q in split_top(M[2])[:-1]:
                if sp.expand(fix(q) - true) != 0:
                    return False, 'the factored form'
        last = M[-1]
        R = {}
        for part in re.split(r',\\ ', last):
            m = re.fullmatch(r'\s*\\lambda = (.*?)(\\?\s*\(\\text\{twice\}\)|\\?\s*\((?:\\text\{)?(\d+)\\?\s*(?:\\text\{)?times\}\))?\s*', part)
            if not m:
                raise Unread(part)
            for z in plusminus(m[1], s.n.read):
                R[z] = 2 if m[2] and 'twice' in m[2] else int(m[3]) if m[3] else 1
        if sum(R.values()) != s.matrix.rows:
            return False, 'the number of eigenvalues'
        for z, k in R.items():
            for j in range(k):
                if abs(num(sp.diff(true, lam, j).subs(lam, z), {})) > 1e-12:
                    return False, 'lambda = %s' % z
        return True, 'the characteristic polynomial and its roots'

    def eigenvector(s, t, M):
        if s.matrix is None:
            raise Unread('no matrix')
        if M[1].strip() != (r'Av = 0' if split_top(M[0])[-1].strip() == '0' else r'(A - \lambda I)v = 0'):
            return False, 'the equation for v'
        if 'complex solution' in t:
            if r'e^{i\beta t} = \cos \beta t + i \sin \beta t' not in M or r'e^{\lambda t} v' not in M:
                return False, "Euler's formula"
        elif 'which gives' in t:
            s.eigen = s.n.read(split_top(M[0])[-1])
            s.chain = [s.n.read(split_top(M[2])[-1])]
            if not s.gives(M[3]):
                return False, 'the solution it gives'
        z = s.n.read(split_top(M[0])[-1])
        s.eigen = z
        v = s.n.read(split_top(M[2])[-1])
        s.chain = [v]
        A = s.matrix
        if v.is_zero_matrix:
            return False, 'v = 0'
        r = (A - z * sp.eye(A.rows)) * v
        if any(abs(num(q, {})) > 1e-12 for q in r):
            return False, '(A - lambda I) v is not 0'
        return True, '(A - lambda I) v = 0'

    def gives(s, t):
        """e^{lambda t}(v_2 + t v) with the vectors of the chain put in solves z' = A z, and has the eigenvalue in its exponent."""
        x, V = s.n.x, sp.symbols('v v_2 v_3 v_4')
        t = re.sub(r'(e\^\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})\s*(?=v|\\left)', r'\1 \\cdot ', t)
        E = s.n.read(t)
        E = E.xreplace({q: V[[str(v) for v in V].index(q.name)] for q in E.free_symbols if q.name in [str(v) for v in V]})
        vec = sp.zeros(s.matrix.rows, 1)
        for k, w in enumerate(s.chain):
            vec += sp.diff(E, V[k]) * w
        if sp.expand(E - sum(sp.diff(E, V[k]) * V[k] for k in range(len(s.chain)))) != 0:
            return False
        lead = sp.diff(E, V[len(s.chain) - 1])
        if not same(lead, sp.exp(s.eigen * x), x):
            return False
        r = sp.diff(vec, x) - s.matrix * vec
        return all(same(q, sp.S.Zero, x) for q in r)

    def solutions(s, t):
        V = [s.n.read(q) for q in re.findall(r'\\begin\{bmatrix\}.*?\\end\{bmatrix\}', t)]
        if not V:
            raise Unread(t)
        x = s.n.x
        for v in V:
            v = v.xreplace({q: x for q in v.free_symbols if q.name == str(x)})
            r = sp.diff(v, x) - s.matrix * v
            if not all(same(q, sp.S.Zero, x) for q in r):
                return False, 'a solution does not solve z\' = A z'
        return True, 'each solves z\' = A z'


def complete(s, sol):
    """As many constants as the order, and independent: the matrix of the derivatives of y, y', ... by the constants is not singular."""
    C = constants(sp.Tuple(*sol))
    rows = [sp.diff(e, s.x, k) for e, n in zip(sol, s.order) for k in range(n)]
    if len(C) != len(rows):
        return False
    J = sp.Matrix([[sp.diff(q, c) for c in C] for q in rows])
    rng = random.Random(5)
    for _ in range(8):
        at = {c: sp.Float(rng.uniform(.3, 1.7), 25) for c in C}
        at[s.x] = sp.Float(points(s, rng, 1)[0], 25)
        try:
            d = num(J.subs(at).det(), {})
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        size = max(abs(num(q, at)) for q in J) ** len(C)
        return abs(d) > 1e-12 * (1 + size)
    raise Unread('the constants')


def equal(a, b, names, seed=2):
    rng, good = random.Random(seed), 0
    for _ in range(12):
        at = {q: sp.Float(rng.uniform(.3, 1.7), 25) for q in names}
        try:
            if not near(num(a, at), num(b, at)):
                return False
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        good += 1
        if good == 4:
            return True
    raise Unread('too few places with a value')


def solved_by(n, V, vy):
    """v = V(x) is v(y) for a solution y of the equation: dv/dx = v'(y) y' with y found from v = vy(y)."""
    Y, x = n.Y[0], n.x
    rng, good = random.Random(4), 0
    for _ in range(12):
        a = sp.Float(points(n, rng, 1)[0], 25)
        try:
            w = num(V.subs(x, a), {})
            ys = [q for q in sp.solve(sp.Eq(vy, sp.Float(w.real, 25)), Y[0]) if q.is_real]
            if not ys:
                continue
            dv = num(sp.diff(V, x).subs(x, a), {})
            ok = any(near(dv, num((sp.diff(vy, Y[0]) * slope(n, n.eqs[0])).subs({Y[0]: q, x: a}), {})) for q in ys)
        except (ZeroDivisionError, TypeError, ValueError, NotImplementedError):
            continue
        if not ok:
            return False
        good += 1
        if good == 4:
            return True
    raise Unread('too few places with a value')


def alike(a, b, n):
    """Two equations in the same unknowns say the same: a = k b with k free of the unknowns and their derivatives."""
    names = [n.x] + [q for Y in n.Y for q in Y]
    rng, k = random.Random(6), None
    for _ in range(10):
        at = {q: sp.Float(rng.uniform(.3, 1.7), 25) for q in names}
        base = dict(at)
        try:
            u, v = num(a, at), num(b, at)
            for q in names[1:]:                     # the ratio must not change when an unknown changes
                at2 = {**base, q: base[q] + sp.Float('0.37')}
                u2, v2 = num(a, at2), num(b, at2)
                if abs(v) > 1e-20 and abs(v2) > 1e-20 and not near(u / v, u2 / v2):
                    return False
        except ZeroDivisionError:
            continue
        if abs(v) < 1e-20:
            if abs(u) > 1e-15:
                return False
            continue
        k = u / v
    return k is not None


def distinct(sols, x):
    try:
        return all(not same(a[0], b[0], x, free=constants(a[0] + b[0])) for i, a in enumerate(sols) for b in sols[i + 1:])
    except Unread:
        return True


def x_of(s):
    return s.n.x


def plusminus(t, value=value):
    t = t.strip()
    if t.startswith('\\pm'):
        z = value(t[3:])
        return [z, -z]
    m = re.fullmatch(r'(.*?) \\pm (.*)', t)
    if m:
        a, b = value(m[1]), value(m[2])
        return [a + b, a - b]
    return [value(t)]


FIXED = [r"x^2 {y}'' + x {y}' + (x^2 - \nu^2) {y} = 0", r"{y}'' = {x}\,{y}", r'{y} = v\,{x}', r'{y} = {x}^r', r'v = {y}^{1-n}', r'e^{\int P\,d{x}}',
         r'(A - \lambda I)v = 0', r'\det(\lambda I - A)', r'e^{i\beta t} = \cos \beta t + i \sin \beta t', r"{y}' + P{y} = Q", r"\left(\mu {y}\right)' = \mu Q",
         r"W = y_1 y_2' - y_2 y_1'", r'{y} = e^{r{x}}', r'y_p = -y_1 \int \frac{y_2\,q}{W}\,d{x} + y_2 \int \frac{y_1\,q}{W}\,d{x}']


def shape(f):
    return re.sub(r'\s+', '', re.sub(r'[-+]|\d', '#', f))


def standard(n, t):
    """A formula that has the shape of a standard one (such as the Wronskian) but differs from it in a sign or a digit."""
    F = [q.replace('{y}', n.fs[0]).replace('{x}', str(n.x)) for q in FIXED]
    for f in maths(t):
        for q in F:
            if shape(f).startswith(shape(q)) and not re.sub(r'\s+', '', f).startswith(re.sub(r'\s+', '', q)):
                return q
    return None


def check(p, r):
    """[(verdict, step text, reason)] for the steps of r, a result of the solver for the problem p."""
    out = []

    def walk(ns, depth, c):
        for n in ns:
            try:
                wrong = standard(c.n, n['t'])
                if re.search(r'_\{?8\d{3}\b', n['t']):
                    ok, why = False, 'an internal name of the solver is shown'
                else:
                    ok, why = (False, 'differs from the standard formula %s' % wrong) if wrong else c.step(n['t'], depth)
                verdict = 'unread' if ok is None else 'right' if ok else 'wrong'
            except Unread as e:
                verdict, why = 'unread', str(e)
            except Exception as e:
                verdict, why = 'unread', '%s: %s' % (type(e).__name__, e)
            if verdict != 'unread' or says(n['t']):
                out.append((verdict, n['t'], why))
            if c.child:
                sub, c.child = c.child, None
                walk(n['s'], 0, sub)
            else:
                walk(n['s'], depth + 1, c)
    walk(r.get('worked') or [], 0, Checker(p, r))
    return out


def says(t):
    """Whether a step states something that can be right or wrong: a formula with an equals sign. A trial function only says what is tried."""
    return any('=' in m for m in maths(t)) and not re.match(r'(For the right side,? try|Try) ', t)

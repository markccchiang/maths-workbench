"""The formulas of the topic pages. What a page shows and what is tested come from the same line, so they cannot drift apart.

    identity: div(f*F) = f*div(F) + dot(grad(f), F)
        holds for all fields. f g h are scalar fields, F G H vector fields, c a constant vector, a b numbers, r the position (x, y, z).
        grad div curl laplacian are calculated with difference quotients and d(f, x) with exact derivatives, for random fields
        at random points, so the two ways of writing a thing are compared and not one with itself.

    value: int(exp(-a*x^2), x, -oo, oo) = sqrt(pi/a) for a>0
        the left side is a problem for the solver; the right side goes through the same check as any answer. It may be a differential equation,
        with C1, C2 on the right side, or [x, y] for a system.

    functions: int(f(x), x, -a, a) = 0 for f odd
        rules about any function: see gr/rules.py.

    coordinates: div(F) = d(r*F.r, r)/r + d(F.phi, phi)/r + d(F.z, z) in cylindrical
        see gr/coordinates.py.

    integral: line(F, edge(S)) = surface(curl(F), S)
    rule: d(f,x,x) > 0, d(f,x,x)*d(f,y,y) - d(f,x,y)^2 > 0 => minimum
    extremum: grad(f) = l*grad(g) with g = 0
        integrals over curves, surfaces and bodies, and statements about largest and smallest values: see gr/theorems.py.

The first two may end in  for CONDITIONS. Every condition the solver would assume must be written, and `fails` tests that a formula does not
hold at a place outside its conditions.
"""
import ast
import random
import re

import mpmath as mp
import sympy as sp

from . import plain
from .problem import TYPES, Answer
from .reader import read

X = sp.symbols('x y z', real=True)
SCALARS, VECTORS, NUMBERS = 'fgh', 'FGH', 'ab'
DIGITS, STEP = 60, mp.mpf(10)**-12
COMPARE = {ast.Gt: '>', ast.GtE: r'\ge', ast.Lt: '<', ast.LtE: r'\le', ast.NotEq: r'\ne'}


class Wrong(Exception):
    """A formula that cannot be read or did not pass its test."""


# --- the formula as a tree: (what, parts...), with its kind, 's' or 'v'

# C a curve from A to B, S a surface, V a body, D a region of the plane z = 0; edge() is what encloses them
PLACES = {'C': 'C', 'S': 'S', 'V': 'V', 'D': 'D'}
EDGE = {'S': 'C', 'V': 'S', 'D': 'C'}
OVER = {'line': ('v', 'C'), 'length': ('s', 'C'), 'surface': ('v', 'S'), 'area': ('s', 'S'), 'volume': ('s', 'V'), 'plane': ('s', 'D')}
ALONG = {'rt': r"\mathbf{r}'(t)", 'ru': r'\mathbf{r}_u', 'rv': r'\mathbf{r}_v'}         # derivatives of the place on a curve or a surface

ARGS = {'grad': 's', 'div': 'v', 'curl': 'v', 'laplacian': None, 'dot': 'vv', 'cross': 'vv', 'norm': 'v', 'along': 'v*'}
GIVES = {'grad': 'v', 'div': 's', 'curl': 'v', 'dot': 's', 'cross': 'v', 'norm': 's'}


def tree(text):
    try:
        n = ast.parse(text.strip().replace('^', '**'), mode='eval').body
    except SyntaxError:
        raise Wrong('cannot read %s' % text)
    return walk(n, text)


def walk(n, text):
    bad = lambda why: Wrong('%s, in  %s' % (why, text))
    go = lambda m: walk(m, text)
    if isinstance(n, ast.Constant) and isinstance(n.value, int):
        return 's', 'number', n.value
    if isinstance(n, ast.Name):
        if n.id in ('x', 'y', 'z') or len(n.id) == 1 and n.id in SCALARS + NUMBERS:
            return 's', 'name', n.id
        if n.id in ALONG:
            return 'v', 'along it', n.id
        if n.id == 'l':
            return 's', 'name', 'l'
        if n.id in ('r', 'c') or len(n.id) == 1 and n.id in VECTORS:
            return 'v', 'name', n.id
        raise bad('the letter %s has no meaning here' % n.id)
    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in VECTORS and n.attr in ('x', 'y', 'z'):
        return 's', 'part', n.value.id, 'xyz'.index(n.attr)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        a = go(n.operand)
        return a[0], 'neg', a
    if isinstance(n, ast.List) and len(n.elts) == 3:
        P = [go(e) for e in n.elts]
        if any(p[0] != 's' for p in P):
            raise bad('a component must be a number')
        return ('v', 'list') + tuple(P)
    if isinstance(n, ast.BinOp):
        a, b = go(n.left), go(n.right)
        k = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div/', ast.Pow: 'pow'}.get(type(n.op))
        if k in ('add', 'sub') and (a[0] == b[0] or (a[0], b[0]) == ('v', 's') and b[1:] == ('number', 0)):
            return a[0], k, a, b
        if k == 'mul' and (a[0], b[0]) != ('v', 'v'):
            return 'v' if 'v' in (a[0], b[0]) else 's', k, a, b
        if k == 'div/' and b[0] == 's':
            if a[1] == 'neg':                       # -a/b is -(a/b)
                return a[0], 'neg', (a[0], k, a[2], b)
            return a[0], k, a, b
        if k == 'pow' and a[0] == b[0] == 's':
            return 's', k, a, b
        raise bad('a number and a vector are mixed up')
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        op = n.func.id
        if op in SCALARS and len(n.args) == 1 and isinstance(n.args[0], ast.Name) and n.args[0].id in 'AB':
            return 's', 'end', op, n.args[0].id
        if op in OVER and len(n.args) == 2:
            a, where = go(n.args[0]), place(n.args[1], bad)
            if (a[0], where[0]) != OVER[op]:
                raise bad('%s is given the wrong kind of thing' % op)
            return 's', 'over', op, a, where
        if op in ('overt', 'overuv') and len(n.args) == 1 and go(n.args[0])[0] == 's':
            return 's', op, go(n.args[0])
        A = [go(q) for q in n.args]
        if op == 'd' and len(A) >= 2 and A[0][1] in ('name', 'part') and all(q[1] == 'name' and q[2] in 'xyz' for q in A[1:]):
            return ('s', 'd') + tuple(A)
        if op in ARGS:
            kinds = ''.join(q[0] for q in A)
            want = ARGS[op]
            if kinds == want or want is None and len(A) == 1 or want == 'v*' and len(A) == 2 and kinds[0] == 'v':
                return (GIVES.get(op) or A[-1][0], op) + tuple(A)
            raise bad('%s is given the wrong kind of thing' % op)
    raise bad('this cannot be used')


def place(n, bad):
    """(kind, name, is it an edge)."""
    if isinstance(n, ast.Name) and n.id in PLACES:
        return n.id, n.id, False
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'edge' and len(n.args) == 1 and isinstance(n.args[0], ast.Name) and n.args[0].id in EDGE:
        return EDGE[n.args[0].id], n.args[0].id, True
    raise bad('the place must be C, S, V, D or edge(S), edge(V), edge(D)')


# --- written as LaTeX

LEVEL = {'over': 2, 'overt': 2, 'overuv': 2, 'add': 1, 'sub': 1, 'neg': 1, 'mul': 2, 'div/': 4, 'dot': 2, 'cross': 2, 'div': 3, 'curl': 3, 'grad': 4, 'laplacian': 4, 'd': 4, 'along': 4}


ON = []                                                      # inside an integral over t or u, v: fields are written with their place


def tex(t, least=0):
    """LaTeX, in brackets when it binds more loosely than `least`."""
    k, P = t[1], t[2:]
    if k == 'number':
        s = str(P[0])
    elif k == 'name':
        s = r'\mathbf{%s}' % P[0] if t[0] == 'v' else r'\lambda' if P[0] == 'l' else P[0]
        if ON and (P[0] in SCALARS or P[0] in VECTORS):
            s += r'(\mathbf{r}(%s))' % ON[-1]
    elif k == 'part':
        s = '%s_%s' % (P[0], 'xyz'[P[1]])
    elif k == 'along it':
        s = ALONG[P[0]]
    elif k == 'end':
        s = r'%s(\mathbf{%s})' % tuple(P)
    elif k == 'over':
        op, a, (kind, name, edge) = P
        sign = {'C': r'\oint' if edge else r'\int', 'S': r'\oiint' if edge else r'\iint', 'V': r'\iiint', 'D': r'\iint'}[kind]
        end = {'line': r' \cdot d\mathbf{r}', 'surface': r' \cdot d\mathbf{S}', 'length': r'\, ds', 'area': r'\, dS', 'volume': r'\, dV', 'plane': r'\, dA'}[op]
        one = a[1:] == ('number', 1)
        s = '%s_{%s} %s%s' % (sign, (r'\partial ' if edge else '') + name, '' if one else tex(a, 4 if op in ('line', 'surface') and a[1] not in ('div', 'curl') else 5 if a[1] in ('div', 'curl') else 2), end)
    elif k in ('overt', 'overuv'):
        ON.append('t' if k == 'overt' else 'u, v')
        try:
            s = r'\int_a^b %s\, dt' % tex(P[0], 2) if k == 'overt' else r'\iint %s\, du\, dv' % tex(P[0], 2)
        finally:
            ON.pop()
    elif k == 'list':
        s = r'\left(%s\right)' % r',\ '.join(tex(q) for q in P)
    elif k in ('add', 'sub'):
        s = '%s %s %s' % (tex(P[0], 1), '+' if k == 'add' else '-', tex(P[1], 1 if k == 'add' else 2))
    elif k == 'neg':
        s = '-' + tex(P[0], 2)
    elif k == 'mul':
        b = tex(P[1], 2 if P[1][1] == 'over' else 4)
        s = tex(P[0], 4 if P[0][1] in ('dot', 'cross') else 2) + ('' if b.startswith(r'\left(') else r'\,') + b
    elif k == 'div/':
        s = r'\frac{%s}{%s}' % (tex(P[0]), tex(P[1]))
    elif k == 'pow':
        s = '%s^{%s}' % (tex(P[0], 5), tex(P[1]))
    elif k == 'norm':
        s = r'\left|%s\right|' % tex(P[0])
    elif k == 'dot':
        s = r'%s \cdot %s' % (tex(P[0], 4 if P[0][1] == 'grad' else 5), tex(P[1], 4 if P[1][1] == 'grad' else 5))
    elif k == 'cross':
        s = r'%s \times %s' % (tex(P[0], 4 if P[0][1] == 'grad' else 5), tex(P[1], 4 if P[1][1] == 'grad' else 5))
    elif k == 'd':
        v = [q[2] for q in P[1:]]
        n = len(v)
        low = ' '.join(r'\partial %s%s' % (w, '^{%d}' % v.count(w) if v.count(w) > 1 else '') for w in dict.fromkeys(v))
        s = r'\frac{\partial%s %s}{%s}' % ('^{%d}' % n if n > 1 else '', tex(P[0]), low)
    elif k == 'along':
        s = r'(%s \cdot \nabla)%s' % (tex(P[0], 5), tex(P[1], 5))
    else:
        s = {'grad': r'\nabla ', 'div': r'\nabla \cdot ', 'curl': r'\nabla \times ', 'laplacian': r'\nabla^2 '}[k] + tex(P[0], 5)
    return s if LEVEL.get(k, 5) >= least else r'\left(%s\right)' % s


# --- worked out with numbers

def field(rng):
    """A smooth function without any symmetry, as an expression."""
    q = lambda: sp.Rational(rng.choice([-1, 1]) * rng.randint(3, 19), 10)
    x, y, z = X
    return (q() * sp.sin(q() * x + q() * y + q() * z + q()) + q() * sp.exp((q() * x + q() * y + q() * z) / 3) + q() * x * y + q() * y * z**2 + q() * x**2 * z + q() * x + q() * y + q() * z)


class World:
    """Random fields, numbers and one point."""

    def __init__(s, seed):
        s.rng = random.Random(seed)
        s.at = {}
        for n in SCALARS:
            s.at[n] = field(s.rng)
        for n in VECTORS:
            s.at[n] = [field(s.rng) for _ in X]
        s.num = {n: mp.mpf(s.rng.choice([-1, 1]) * s.rng.randint(30, 300)) / 97 for n in NUMBERS}
        s.c = [mp.mpf(s.rng.randint(-300, 300)) / 89 for _ in X]
        s.fast = {}

    def point(s):
        return [mp.mpf(s.rng.randint(-200, 200)) / 101 for _ in X]

    def look(s, e, p):
        if e not in s.fast:
            s.fast[e] = sp.lambdify(X, e, 'mpmath')
        return mp.mpf(s.fast[e](*p))

    def value(s, t, p):
        k, P = t[1], t[2:]
        V = lambda q, at=p: s.value(q, at)
        if k == 'number':
            return mp.mpf(P[0])
        if k == 'name':
            n = P[0]
            return (p['xyz'.index(n)] if n in 'xyz' else s.num[n] if n in s.num else list(p) if n == 'r' else s.c if n == 'c' else
                    [s.look(e, p) for e in s.at[n]] if n in VECTORS else s.look(s.at[n], p))
        if k == 'part':
            return s.look(s.at[P[0]][P[1]], p)
        if k == 'list':
            return [V(q) for q in P]
        if k == 'd':
            n = P[0]
            e = s.at[n[2]][n[3]] if n[1] == 'part' else s.at[n[2]] if n[2] in SCALARS else None
            if e is None:
                raise Wrong('d( , ) is for f, g, h and for parts such as F.x')
            return s.look(sp.diff(e, *[X['xyz'.index(q[2])] for q in P[1:]]), p)
        both = lambda a, b, g: [g(u, v) for u, v in zip(a, b)] if isinstance(a, list) else g(a, b)
        if k in ('add', 'sub'):
            b = V(P[1])
            a = V(P[0])
            return both(a, b if isinstance(b, list) or not isinstance(a, list) else [b] * 3, (lambda u, v: u + v) if k == 'add' else lambda u, v: u - v)
        if k == 'neg':
            a = V(P[0])
            return [-u for u in a] if isinstance(a, list) else -a
        if k in ('mul', 'div/'):
            a, b = V(P[0]), V(P[1])
            b = 1 / b if k == 'div/' else b
            return [u * b for u in a] if isinstance(a, list) else [a * u for u in b] if isinstance(b, list) else a * b
        if k == 'pow':
            return V(P[0])**V(P[1])
        if k == 'norm':
            return mp.sqrt(sum(u * u for u in V(P[0])))
        if k == 'dot':
            return sum(u * v for u, v in zip(V(P[0]), V(P[1])))
        if k == 'cross':
            (a, b, c), (u, v, w) = V(P[0]), V(P[1])
            return [b * w - c * v, c * u - a * w, a * v - b * u]
        # the operators, by difference quotients
        def step(q, i):
            hi, lo = list(p), list(p)
            hi[i] += STEP
            lo[i] -= STEP
            return both(V(q, hi), V(q, lo), lambda u, v: (u - v) / (2 * STEP))
        if k == 'grad':
            return [step(P[0], i) for i in range(3)]
        if k == 'div':
            return sum(step(P[0], i)[i] for i in range(3))
        if k == 'curl':
            D = [step(P[0], i) for i in range(3)]                 # D[i][j]: the derivative of component j in direction i
            return [D[1][2] - D[2][1], D[2][0] - D[0][2], D[0][1] - D[1][0]]
        if k == 'along':
            A, D = V(P[0]), [step(P[1], i) for i in range(3)]
            return [sum(A[i] * D[i][j] for i in range(3)) for j in range(3)] if isinstance(D[0], list) else sum(A[i] * D[i] for i in range(3))
        if k == 'laplacian':
            T = None
            for i in range(3):
                hi, lo = list(p), list(p)
                hi[i] += STEP
                lo[i] -= STEP
                q = both(both(V(P[0], hi), V(P[0], lo), lambda u, v: u + v), V(P[0]), lambda u, v: (u - 2 * v) / STEP**2)
                T = q if T is None else both(T, q, lambda u, v: u + v)
            return T
        raise Wrong('cannot calculate %s' % k)


def sides(text):
    """The two sides and the conditions of  left = right for conditions."""
    body, _, when = text.partition(' for ')
    depth, cuts = 0, []
    for i, ch in enumerate(body):
        depth += (ch in '([{') - (ch in ')]}')
        if ch == '=' and not depth and body[i - 1] not in '<>!=' and body[i + 1:i + 2] != '=':
            cuts.append(i)
    if len(cuts) != 1:
        raise Wrong('a formula has one equals sign outside brackets:  %s' % text)
    return body[:cuts[0]].strip(), body[cuts[0] + 1:].strip(), when.strip()


def conditions(when):
    """Conditions of an identity, such as norm(r)>0: [(left, how, right)]."""
    out = []
    for c in filter(None, (q.strip() for q in when.split(','))):
        n = ast.parse(c.replace('^', '**'), mode='eval').body
        if not isinstance(n, ast.Compare) or len(n.ops) != 1 or type(n.ops[0]) not in COMPARE:
            raise Wrong('cannot read the condition %s' % c)
        out.append((walk(n.left, c), type(n.ops[0]), walk(n.comparators[0], c)))
    return out


MEETS = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.NotEq: lambda a, b: a != b}


def off(world, A, B, p):
    """How far the two sides are apart at a point, against their size."""
    a, b = world.value(A, p), world.value(B, p)
    a = a if isinstance(a, list) else [a]
    b = b if isinstance(b, list) else [b] * len(a)
    return max(abs(u - v) for u, v in zip(a, b)) / (1 + max(abs(u) for u in a + b))


def identity(text, fails=None, seed=1, worlds=3, points=2):
    """Test an identity; returns its LaTeX and that of its conditions."""
    l, r, when = sides(text)
    A, B, C = tree(l), tree(r), conditions(when)
    if A[0] != B[0] and not (A[0] == 'v' and B[1:] == ('number', 0)):
        raise Wrong('one side is a number and the other a vector:  %s' % text)
    with mp.workdps(DIGITS):
        for w in range(worlds):
            W, n = World('%s %d' % (seed, w)), 0
            for _ in range(60):
                p = W.point()
                if n == points:
                    break
                try:
                    if not all(MEETS[how](W.value(u, p), W.value(v, p)) for u, how, v in C):
                        continue
                    e = off(W, A, B, p)
                except ZeroDivisionError:
                    raise Wrong('%s  has no value at %s, so a condition is missing' % (text, ', '.join(mp.nstr(q, 4) for q in p)))
                if not e < mp.mpf(10)**-15:
                    raise Wrong('the two sides differ by %s (relative):  %s' % (mp.nstr(e, 3), text))
                n += 1
            if n < points:
                raise Wrong('no point meets the conditions of  %s' % text)
        if fails:
            at = dict(q.split('=') for q in fails.replace(' ', '').split(','))
            p = [mp.mpf(sp.Rational(at[k]).p) / sp.Rational(at[k]).q for k in 'xyz']
            try:
                holds = off(W, A, B, p) < mp.mpf(10)**-15
            except ZeroDivisionError:
                holds = False
            if holds:
                raise Wrong('the formula also holds at %s:  %s' % (fails, text))
    right = r'\mathbf{0}' if A[0] == 'v' and B[0] == 's' else tex(B)
    return '%s = %s' % (tex(A), right), [r'%s %s %s' % (tex(u), COMPARE[how], tex(v)) for u, how, v in C]


def value(text, fails=None):
    """Test a formula whose left side is a problem for the solver; returns its LaTeX and that of its conditions."""
    l, r, when = sides(text)
    p = read(l + (' for ' + when if when else ''))
    if p.assumed:
        raise Wrong('the condition %s must be written:  %s' % (', '.join(map(str, p.assumed)), text))
    if 'inner' in p.data:                               # a line or surface integral
        return _over(p, r, text)
    level, v = _checked(p, r)
    if level not in ('yes', 'twice'):
        raise Wrong('the solver\'s check says "%s":  %s' % (level, text))
    if fails:
        try:
            q = read('%s for %s' % (l, fails))
            at = {sp.Symbol(k): plain.read(u) for k, u in (c.split('=') for c in fails.split(','))}
            held = _checked(q, str(plain.read(r).subs(at)))[0]
        except Wrong:
            held = 'no'
        if held in ('yes', 'twice'):
            raise Wrong('the formula also holds for %s:  %s' % (fails, text))
    c = ', '.join(sp.latex(c, ln_notation=True) for c in p.conditions)
    if p.type in ('ode', 'odes'):
        fs, x = [p.data['f']] if p.type == 'ode' else p.data['fs'], sp.latex(p.data['x'])
        return r'%s\quad\Longrightarrow\quad %s' % (p.latex(), r',\quad '.join(r'%s = %s' % (f, sp.latex(e, ln_notation=True)) for f, e in zip(fs, v if p.type == 'odes' else [v]))), [c] if c else []
    return '%s = %s' % (p.latex(), sp.latex(v, ln_notation=True)), [c] if c else []


def _over(p, r, text):
    from .types.vector import agrees, head
    q = p.data['inner']
    level, v = _checked(q, r)
    if level not in ('yes', 'twice') or agrees(p):
        raise Wrong('the solver\'s check says "%s":  %s' % (agrees(p) or level, text))
    left, where = head(p)
    c = ', '.join(sp.latex(c, ln_notation=True) for c in p.conditions)
    return '%s = %s' % (left, sp.latex(v, ln_notation=True)), [z for z in (where, c) if z]


def _checked(p, r):
    v = sp.Tuple(*[plain.read(q) for q in r.strip()[1:-1].split(',')]) if p.type == 'odes' else plain.read(r)
    own = {sp.Symbol(s.name): s for s in list(p.letters) + [p.data[k] for k in ('x', 's', 't') if isinstance(p.data.get(k), sp.Symbol)]}
    v = v.xreplace(own)
    lost = [s.name for s in v.free_symbols if s not in own.values() and not (p.type in ('ode', 'odes') and re.fullmatch(r'C_?\d', s.name))]
    if lost:
        raise Wrong('the letter %s is only on the right side' % ', '.join(lost))
    c = TYPES[p.type].checker(p)
    a = Answer(v, 'x')
    got = c.check(a)
    return got.level, v


def test(kind, text, fails=None):
    text = re.sub(r'\s+', ' ', text.strip())
    from . import coordinates, rules, theorems
    return {'functions': rules.test, 'coordinates': coordinates.test, 'identity': identity, 'value': value, 'integral': theorems.integral, 'rule': theorems.rule, 'extremum': theorems.extremum}[kind](text, fails)

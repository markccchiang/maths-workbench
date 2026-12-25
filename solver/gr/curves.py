"""Curves: curvature, radius of curvature, torsion, the unit tangent, principal normal and binormal (the Frenet frame), and arc length.

    curvature([cos(t), sin(t), t], t)       curvature(x^3, x, 1)        curvature(x^2/a^2 + y^2/b^2 = 1, [a, 0])
    curvatureradius(x^3, x)      torsion([t, t^2, t^3], t, 1)      tangent([..], t)   normal([..], t)   binormal([..], t)   frenet([..], t, 0)
    arclength([t^2, t^3], t, 0, 1)          arclength(cosh(x), x, 0, 1)

A curve is a list [x(t), y(t)] or [x(t), y(t), z(t)] in its parameter, a graph y = f(x), or an equation F(x, y) = 0. These are problems
of the kind 'vector' (gr/types/vector.py), which reads, checks and shows them; arc length is the line integral of 1 there. The answer
comes from SymPy's derivatives and the usual formulas. The check does not use them: the derivatives of the curve are difference
quotients (or Cauchy's integrals) of its values, and a curve F(x, y) = 0 is followed numerically, y found from F at each x.
"""
import re

import mpmath as mp
import sympy as sp

from . import plain
from .latex import Bad

OPS = {'curvature': 'curvature', 'radiusofcurvature': 'radius', 'curvatureradius': 'radius', 'torsion': 'torsion',
       'tangent': 'tangent', 'unittangent': 'tangent', 'normal': 'normal', 'principalnormal': 'normal', 'unitnormal': 'normal',
       'binormal': 'binormal', 'frenet': 'frenet', 'tnb': 'frenet', 'arclength': 'arclength', 'curvelength': 'arclength'}
NOUN = {'curvature': 'curvature', 'radius': 'radius of curvature', 'torsion': 'torsion', 'tangent': 'unit tangent vector',
        'normal': 'principal unit normal vector', 'binormal': 'unit binormal vector', 'frenet': 'Frenet frame', 'arclength': 'arc length'}
SYMBOL = {'curvature': r'\kappa', 'radius': r'R', 'torsion': r'\tau', 'tangent': r'\mathbf{T}', 'normal': r'\mathbf{N}', 'binormal': r'\mathbf{B}'}
L = lambda e: sp.latex(e, ln_notation=True)
vec = lambda F: r'\left(%s\right)' % r',\ '.join(L(z) for z in F)
HELP = {'arclength': 'please type  arclength([x(t), y(t)], t, from, to)  or  arclength(f, x, from, to)',
        'other': 'please type  %s([x(t), y(t), z(t)], t)  or  %s(f, x)  for a graph y = f(x), with a point after it if you like, as in  %s(x^3, x, 1)'}


# --- reading

def read(word, op, P, words, t):
    """The problem for one of the commands above; P are the parts between the commas."""
    from .types.vector import components, integral, names
    if op in tangents.NOUN:
        return tangents.read(word, op, P, words, t)
    if op == 'arclength':
        return arclength(P, words, t, components, integral)
    C = components(P[0])
    rest = P[1:]
    help_ = HELP['other'] % (word, word, word)
    d = dict(op=op)
    if C is not None:                                         # [x(t), y(t), z(t)]
        if not 2 <= len(C) <= 3:
            raise Bad('a curve has two or three components')
        free = set().union(*(z.free_symbols for z in C))
        if rest and plain.read(rest[0]).is_Symbol:
            s = plain.read(rest[0])
            rest = rest[1:]
        else:
            guess = [v for v in sp.symbols('t s u theta phi') if v in free]
            if len(guess) != 1:
                raise Bad('please name the parameter of the curve, as in  %s([cos(t), sin(t)], t)' % word)
            s = guess[0]
        if s not in free:
            raise Bad('the curve does not depend on %s' % s)
        d.update(form='param', f=list(C), xs=[s])
    elif re.search(r'(?<![<>=!])=(?!=)', P[0]):               # y = f(x), or F(x, y) = 0
        lhs, rhs = P[0].split('=', 1)
        lhs, rhs = plain.read(lhs), plain.read(rhs)
        x, y = sp.symbols('x y')
        if lhs == y and y not in rhs.free_symbols:
            d.update(form='graph', f=[x, rhs], xs=[x])
        else:
            E = lhs - rhs
            if not {x, y} <= E.free_symbols:
                raise Bad('an equation of a curve needs x and y, as in  %s(x^2 + y^2 = 4, [0, 2])' % word)
            if op not in ('curvature', 'radius'):
                raise Bad('%s needs the curve by a parameter, as in  %s([cos(t), sin(t)], t)' % (word, word))
            d.update(form='implicit', f=E, xs=[x, y], typed=(lhs, rhs))
            if rest:
                at = components(rest[0])
                if at is None or len(at) != 2:
                    raise Bad('the point needs two numbers, as in  [a, 0]')
                d['at'] = at
                rest = rest[1:]
    else:                                                     # a graph y = f(x)
        f = plain.read(P[0])
        if rest and plain.read(rest[0]).is_Symbol:
            x = plain.read(rest[0])
            rest = rest[1:]
        else:
            x = sp.Symbol('x')
        if x not in f.free_symbols and f.free_symbols:
            raise Bad(help_)
        d.update(form='graph', f=[x, f], xs=[x])
    if d['form'] != 'implicit' and rest:
        if len(rest) > 1 or components(rest[0]) is not None:
            raise Bad(help_)
        d['at'] = [plain.read(rest[0])]
        rest = []
    if rest:
        raise Bad(help_)
    if op in ('torsion', 'binormal') and len(d['f']) != 3:
        raise Bad('the %s needs a curve in space, with three components' % NOUN[op].replace('unit ', '').replace(' vector', ''))
    return settled(d, words, t)


def settled(d, words, t):
    """Letters other than the variables: positive unless the conditions say otherwise, as in the rest of vector calculus."""
    from .problem import Problem
    from .reader import settle
    from .types.integral import _conditions
    cs, whole = _conditions(words)
    pieces = d['f'] if isinstance(d['f'], list) else [d['f']]
    more = list(d.get('at') or [])
    free = set().union(*[e.free_symbols for e in pieces + more], *[(c.lhs + c.rhs).free_symbols for c in cs]) - set(d['xs'])
    new, assumed, _ = settle([sp.Add(*free)] if free else [], list(cs), set(whole), None)
    R = {x: sp.Symbol(x.name, real=True) for x in d['xs']}              # the variables are real: |r'| and roots simplify
    sub = lambda e: sp.sympify(e).xreplace(new).xreplace(R)
    d['f'] = [sub(z) for z in pieces] if isinstance(d['f'], list) else sub(d['f'])
    if 'typed' in d:
        d['typed'] = [tuple(sub(z) for z in q) for q in d['typed']] if d['form'] == 'meet' else tuple(sub(z) for z in d['typed'])
    if d.get('at'):
        d['at'] = [sub(z) for z in d['at']]
        if any(z.free_symbols & set(R.values()) for z in d['at']):
            raise Bad('the point must be given by numbers or letters, not by the variable')
    d['xs'] = [R[x] for x in d['xs']]
    if (d['op'] in ('normal', 'binormal', 'torsion', 'frenet') or d['op'] in tangents.NOUN and tangents.bent(d)) and d['form'] in ('param', 'graph'):
        r1, r2, _ = parts(d['f'], d['xs'][0], d.get('at'))
        if all(sp.simplify(z) == 0 for z in cross(r1, r2)):
            raise Bad('the curve is straight%s, so it has no principal normal, binormal or torsion' % (' there' if d.get('at') else ''))
    if d['op'] in tangents.NOUN:
        tangents.on_it(d)
    elif d['form'] == 'implicit' and d.get('at'):
        x, y = d['xs']
        off = sp.simplify(d['f'].subs({x: d['at'][0], y: d['at'][1]}))
        if off != 0:
            raise Bad('the point %s is not on the curve' % vec(d['at']))
    return Problem('vector', t, d, [new[k] for k in sorted(new, key=str)], [type(c)(c.lhs.xreplace(new), c.rhs.xreplace(new), evaluate=False) for c in cs], assumed)


def arclength(P, words, t, components, integral):
    """The line integral of 1 along the curve, from gr/types/vector.py."""
    if len(P) != 4:
        raise Bad(HELP['arclength'])
    C = components(P[0])
    if C is None:                                             # a graph y = f(x): the curve (u, f(u))
        x = plain.read(P[1])
        if not x.is_Symbol:
            raise Bad(HELP['arclength'])
        f = plain.read(re.sub(r'^\s*y\s*=(?!=)', '', P[0]))
        u = next(v for v in sp.symbols('t s u w') if v not in f.free_symbols)
        P = ['1', '[%s, %s]' % (u, sp.sstr(f.subs(x, u)).replace('**', '^')), str(u), P[2], P[3]]
        graph = (x, f)
    else:
        P = ['1'] + P
        graph = None
    p = integral('line', sp.Integer(1), None, P, words, t, 'arclength')
    p.data.update(arc=True, graph=graph)
    return p


# --- the answer, by SymPy

def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def parts(C, s, at=None):
    """r', r'', r''' in space (a plane curve gets z = 0), at the point when there is one."""
    C3 = list(C) + [sp.Integer(0)] * (3 - len(C))
    R = [[sp.diff(z, s, k) for z in C3] for k in (1, 2, 3)]
    if at:
        R = [[z.subs(s, at[0]) for z in r] for r in R]
    return R


def value(d, short):
    op, xs = d['op'], d['xs']
    if op in tangents.NOUN:
        return tangents.value(d, short)
    if d['form'] == 'implicit':
        x, y = xs
        F = d['f']
        Fx, Fy = sp.diff(F, x), sp.diff(F, y)
        top = sp.Abs(sp.diff(F, y, 2) * Fx**2 - 2 * sp.diff(F, x, y) * Fx * Fy + sp.diff(F, x, 2) * Fy**2)
        bottom = (Fx**2 + Fy**2)**sp.Rational(3, 2)
        if d.get('at'):
            on = {x: d['at'][0], y: d['at'][1]}
            top, bottom = short(top.subs(on)), short(bottom.subs(on))
            if bottom == 0:
                raise ValueError('the curve has no tangent at this point')
        k = short(top / bottom)
        return k if op == 'curvature' else short(1 / k)
    C, (s,) = d['f'], xs
    r1, r2, r3 = parts(C, s, d.get('at'))
    c = [short(z) for z in cross(r1, r2)]
    speed = short(sp.sqrt(sum(z**2 for z in r1)))
    size = short(sp.sqrt(sum(z**2 for z in c)))
    if speed == 0:
        raise ValueError('the curve stops here: r\' = 0')
    n = len(C)
    if op == 'curvature':
        return short(size / speed**3)
    if op == 'radius':
        return short(speed**3 / size)
    if op == 'tangent':
        return sp.Tuple(*[short(z / speed) for z in r1[:n]])
    if size == 0:
        raise ValueError('the curve is straight here, so it has no principal normal')
    if op == 'torsion':
        return short(sum(a * b for a, b in zip(c, r3)) / size**2)
    B = [short(z / size) for z in c]
    N = [short(z / (size * speed)) for z in cross(c, r1)]
    if op == 'binormal':
        return sp.Tuple(*B)
    if op == 'normal':
        return sp.Tuple(*N[:n])
    T = [short(z / speed) for z in r1]
    return sp.ImmutableMatrix([T[:n], N[:n]] + ([B] if n == 3 else []))


def shape(d):
    """How many numbers the answer has, and the matrix shape of a Frenet frame."""
    op, n = d['op'], len(d['f']) if isinstance(d['f'], list) else 2
    if op in ('tangent', 'normal', 'binormal'):
        return n, None
    if op == 'frenet':
        return n * n, (n, n)
    return 1, None


# --- the check, without SymPy's derivatives

def numbers(d, at, way, partial_, build):
    """The answer at one place, from values of the curve only."""
    op, xs = d['op'], d['xs']
    if d['form'] == 'implicit':
        return [implicit(d, at, way, partial_, build)]
    (s,) = xs
    B = [build(z) for z in d['f']]
    here = dict(at)
    if d.get('at'):
        here[s] = mp.mpmathify(build(d['at'][0])(at))
    R = [[mp.re(partial_(b, here, s, k, way)) for b in B] + [mp.mpf(0)] * (3 - len(B)) for k in (1, 2, 3)]      # Cauchy's integral leaves a tiny imaginary part
    r1, r2, r3 = R
    c = cross(r1, r2)
    speed, size = mp.sqrt(sum(z**2 for z in r1)), mp.sqrt(sum(z**2 for z in c))
    scale = 1 + speed**2
    if abs(speed) < mp.mpf('1e-12'):
        raise ZeroDivisionError
    if op == 'curvature':
        return [size / speed**3]
    if op == 'radius':
        return [speed**3 / size]
    n = len(B)
    T = [z / speed for z in r1]
    if op == 'tangent':
        return T[:n]
    if size < mp.mpf('1e-9') * scale:                         # straight here: N and B do not exist
        raise ZeroDivisionError
    if op == 'torsion':
        return [sum(a * b for a, b in zip(c, r3)) / size**2]
    Bv = [z / size for z in c]
    N = cross(Bv, T)
    if op == 'binormal':
        return Bv
    if op == 'normal':
        return N[:n]
    return T[:n] + N[:n] + (Bv if n == 3 else [])


def root(F, fixed, free, guess):
    """The value of `free` near `guess` with F = 0, the other variable fixed."""
    return mp.findroot(lambda z: F({**fixed, free: z}), guess)


def implicit(d, at, way, partial_, build):
    """The curvature of F(x, y) = 0 at a point on it: y found from F near each x (or x near each y where the curve is steep), and
    kappa = |y''| / (1 + y'^2)^(3/2) from difference quotients of that function."""
    x, y = d['xs']
    F = build(d['f'])
    if d.get('at'):
        P = {x: mp.mpmathify(build(d['at'][0])(at)), y: mp.mpmathify(build(d['at'][1])(at))}
    else:
        P = {x: at[x], y: at[y]}
    base = {k: v for k, v in at.items() if k not in (x, y)}
    Fx, Fy = (partial_(F, {**base, **P}, v, 1, 'step') for v in (x, y))
    u, w = (x, y) if abs(Fy) >= abs(Fx) else (y, x)          # w as a function of u
    g = lambda q: root(F, {**base, u: q[u]}, w, P[w])
    g1, g2 = (mp.re(partial_(g, {**base, u: P[u]}, u, k, way)) for k in (1, 2))
    k = abs(g2) / (1 + g1**2) ** mp.mpf(1.5)
    return k if d['op'] == 'curvature' else 1 / k


def on_curve(d, rng, letters):
    """A point on F(x, y) = 0, found numerically, for a check of an answer in x and y."""
    from .numeric import build
    x, y = d['xs']
    F = build(d['f'])
    for _ in range(12):
        u, w = (x, y) if rng.random() < .5 else (y, x)
        q = mp.mpf(rng.randint(-250, 250)) / 97
        for g in (0, 1, -1, 3, -3):
            try:
                z = root(F, {**letters, u: q}, w, mp.mpf(g) + mp.mpf(rng.random()) / 7)
            except (ValueError, ZeroDivisionError, TypeError):
                continue
            if mp.isfinite(z) and abs(mp.im(z)) < mp.mpf('1e-25') and abs(F({**letters, u: q, w: mp.re(z)})) < mp.mpf('1e-20'):
                return {u: q, w: mp.re(z)}
    return None


# --- the page

def curve_tex(d):
    if d['form'] == 'graph':
        return 'y = ' + L(d['f'][1])
    if d['form'] == 'implicit':
        return '%s = %s' % tuple(L(z) for z in d['typed'])
    return r'\mathbf{r}(%s) = %s' % (L(d['xs'][0]), vec(d['f']))


def noun(d):
    return tangents.noun(d) if d['op'] in tangents.NOUN else NOUN[d['op']]


def head(d):
    """The left side of the answer, and the curve with the point."""
    op = d['op']
    if op in tangents.NOUN:
        return tangents.head(d)
    if op == 'frenet':
        h = r'\left(\mathbf{T},\ \mathbf{N}%s\right)' % (r',\ \mathbf{B}' if len(d['f']) == 3 else '')
    else:
        h = SYMBOL[op]
    w = curve_tex(d)
    if d.get('at'):
        w += r'\quad\text{at }' + (vec(d['at']) if d['form'] == 'implicit' else '%s = %s' % (L(d['xs'][0]), L(d['at'][0])))
    return h, w


def statement(d, v):
    if d['op'] in tangents.NOUN:
        return tangents.statement(d, v)
    h, w = head(d)
    if d['op'] == 'frenet':
        rows = [list(v.row(i)) for i in range(v.rows)]
        body = r',\quad '.join(r'%s = %s' % (n, vec(r)) for n, r in zip((r'\mathbf{T}', r'\mathbf{N}', r'\mathbf{B}'), rows))
        return body + r',\qquad ' + w
    return h + ' = ' + (vec(v) if isinstance(v, sp.Tuple) else L(v)) + r',\qquad ' + w


def check_text(d):
    if d['op'] in tangents.NOUN:
        return tangents.check_text(d)
    if d['form'] == 'implicit':
        return ('Points on the curve were found numerically, and the answer equals the curvature there, from difference quotients of y as a '
                'function of x (or of x as a function of y where the curve is steep).')
    return "The answer equals the formula worked out from the curve's derivatives r', r'', r''', calculated as difference quotients from what was typed."


# --- worked steps

def steps(p, a, node):
    d = p.data
    if d['op'] in tangents.NOUN:
        return tangents.steps(p, a, node)
    op, v = d['op'], a.value
    if d['form'] == 'implicit':
        x, y = d['xs']
        F = d['f']
        D = lambda *w: sp.simplify(sp.diff(F, *w))
        ns = [node(r'For a curve $F(x, y) = 0$, $\kappa = \frac{\left|F_{yy} F_x^2 - 2 F_{xy} F_x F_y + F_{xx} F_y^2\right|}{\left(F_x^2 + F_y^2\right)^{3/2}}$'),
              node(r'Here $F_x = %s$, $F_y = %s$, $F_{xx} = %s$, $F_{xy} = %s$, $F_{yy} = %s$' % (L(D(x)), L(D(y)), L(D(x, 2)), L(D(x, y)), L(D(y, 2))))]
        if d.get('at'):
            ns.append(node(r'At $%s$ they are $F_x = %s$, $F_y = %s$, $F_{xx} = %s$, $F_{xy} = %s$, $F_{yy} = %s$' % (
                vec(d['at']), *(L(sp.simplify(e.subs({x: d['at'][0], y: d['at'][1]}))) for e in (D(x), D(y), D(x, 2), D(x, y), D(y, 2))))))
        last = r'So $\kappa = %s$' % L(v) if op == 'curvature' else r'So $\kappa = %s$, and the radius of curvature is $R = \frac{1}{\kappa} = %s$' % (L(sp.simplify(1 / v)), L(v))
        return ns + [node(last)]
    (s,) = d['xs']
    S = L(s)
    C = d['f']
    n = len(C)
    r1, r2, r3 = parts(C, s)
    simp = lambda e: sp.simplify(e)
    ns = []
    if d['form'] == 'graph':
        ns.append(node(r'Take $x$ as the parameter: $\mathbf{r}(x) = \left(x,\ %s\right)$' % L(C[1])))
    ns.append(node(r"$\mathbf{r}' = %s$, $\mathbf{r}'' = %s$%s" % (vec([simp(z) for z in r1[:n]]), vec([simp(z) for z in r2[:n]]),
                                                                    r", $\mathbf{r}''' = %s$" % vec([simp(z) for z in r3]) if op == 'torsion' else '')))
    here = ''
    if d.get('at'):
        r1, r2, r3 = parts(C, s, d['at'])
        here = r'At $%s = %s$: ' % (S, L(d['at'][0]))
        ns.append(node(here + r"$\mathbf{r}' = %s$, $\mathbf{r}'' = %s$%s" % (vec([simp(z) for z in r1[:n]]), vec([simp(z) for z in r2[:n]]),
                                                                            r", $\mathbf{r}''' = %s$" % vec([simp(z) for z in r3]) if op == 'torsion' else '')))
    speed = simp(sp.sqrt(sum(z**2 for z in r1)))
    c = [simp(z) for z in cross(r1, r2)]
    size = simp(sp.sqrt(sum(z**2 for z in c)))
    if n == 2:
        ns.append(node(r"$|\mathbf{r}'| = %s$ and $x' y'' - y' x'' = %s$" % (L(speed), L(c[2]))))
    else:
        ns.append(node(r"$|\mathbf{r}'| = %s$, $\mathbf{r}' \times \mathbf{r}'' = %s$ and $|\mathbf{r}' \times \mathbf{r}''| = %s$" % (L(speed), vec(c), L(size))))
    cr = r"\left|x' y'' - y' x''\right|" if n == 2 else r"|\mathbf{r}' \times \mathbf{r}''|"
    if op == 'curvature':
        ns.append(node(r"$\kappa = \frac{%s}{|\mathbf{r}'|^3} = %s$" % (cr, L(v))))
    elif op == 'radius':
        ns.append(node(r"$R = \frac{1}{\kappa} = \frac{|\mathbf{r}'|^3}{%s} = %s$" % (cr, L(v))))
    elif op == 'torsion':
        ns.append(node(r"$\tau = \frac{(\mathbf{r}' \times \mathbf{r}'') \cdot \mathbf{r}'''}{|\mathbf{r}' \times \mathbf{r}''|^2} = \frac{%s}{%s} = %s$" % (
            L(simp(sum(a * b for a, b in zip(c, r3)))), L(simp(size**2)), L(v))))
    else:
        T = r"$\mathbf{T} = \frac{\mathbf{r}'}{|\mathbf{r}'|}$"
        B = r"$\mathbf{B} = \frac{\mathbf{r}' \times \mathbf{r}''}{|\mathbf{r}' \times \mathbf{r}''|}$"
        if op == 'tangent':
            ns.append(node(T + r', so $\mathbf{T} = %s$' % vec(v)))
        elif op == 'binormal':
            ns.append(node(B + r', so $\mathbf{B} = %s$' % vec(v)))
        elif op == 'normal':
            ns.append(node(r"$\mathbf{N} = \mathbf{B} \times \mathbf{T}$, the unit vector towards the inside of the bend%s: $\mathbf{N} = %s$" % (
                r" (for a plane curve, $\mathbf{T}$ turned a right angle towards the side where it bends)" if n == 2 else '', vec(v))))
        else:
            rows = [list(v.row(i)) for i in range(v.rows)]
            ns.append(node(T + ' = ' + '$%s$' % vec(rows[0])))
            if n == 3:
                ns.append(node(B + ' = ' + '$%s$' % vec(rows[2])))
            ns.append(node(r"$\mathbf{N} = \mathbf{B} \times \mathbf{T} = %s$" % vec(rows[1])))
    return ns


from . import tangents  # noqa: E402  (it uses settled and curve_tex from here)

OPS.update(tangents.OPS)
NOUN.update(tangents.NOUN)

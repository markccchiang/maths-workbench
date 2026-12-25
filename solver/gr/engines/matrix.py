"""SymPy's and Maxima's answers for matrices (see gr/types/matrix.py)."""
import re

import sympy as sp
from sympy.matrices.exceptions import MatrixError

from .. import maxima
from ..fns import to_sympy
from ..problem import Answer


def sympy_answer(op, A, lam):
    A = sp.Matrix(A)
    if op == 'det':
        return sp.factor(sp.simplify(A.det())) if A.free_symbols else A.det()
    if op == 'trace':
        return A.trace()
    if op == 'charpoly':
        return A.charpoly(lam).as_expr()
    if op == 'inverse':
        return sp.ImmutableMatrix(sp.simplify(A.inv()))
    if op == 'transpose':
        return sp.ImmutableMatrix(A.T)
    if op == 'rank':
        return sp.Integer(A.rank(simplify=True))
    if op == 'rref':
        return sp.ImmutableMatrix(A.rref(simplify=True)[0])
    if op == 'nullspace':
        return sp.Tuple(*[sp.ImmutableMatrix(v) for v in A.nullspace(simplify=True)])
    if op == 'eigenvalues':
        return sp.Tuple(*[sp.Tuple(v, m) for v, m in A.eigenvals().items()])
    if op == 'eigenvectors':
        return sp.Tuple(*[sp.Tuple(v, m, sp.Tuple(*[sp.ImmutableMatrix(sp.simplify(w)) for w in vs])) for v, m, vs in A.eigenvects()])
    if op == 'evaluate':
        return sp.ImmutableMatrix(sp.simplify(A))
    raise ValueError(op)


def sympy_run(p, seconds=25):
    d = p.data
    try:
        yield Answer(sympy_answer(d['op'], to_sympy(d['A']), d['lam']), 'sympy')
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, MatrixError):
        return


COMMAND = {'det': 'determinant(%s)', 'trace': 'mat_trace(%s)', 'inverse': 'invert(%s)', 'transpose': 'transpose(%s)', 'rank': 'rank(%s)',
           'nullspace': 'args(nullspace(%s))', 'eigenvalues': 'eigenvalues(%s)', 'eigenvectors': 'eigenvectors(%s)', 'evaluate': '%s',
           'charpoly': 'expand(charpoly(%s,%s)*(-1)^length(%s))'}


def split(t):
    """Top-level items of a Maxima list's inside."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(t):
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif ch == ',' and depth == 0:
            out.append(t[start:i])
            start = i + 1
    out.append(t[start:])
    return [z.strip() for z in out if z.strip()]


def value(t, names):
    """Maxima output: matrix(...), [...] lists, or a single expression."""
    t = t.strip()
    if t.startswith('matrix(') and t.endswith(')'):
        rows = [[maxima.parse(e, names) for e in split(r.strip()[1:-1])] for r in split(t[7:-1])]
        return sp.ImmutableMatrix(rows)
    if t.startswith('[') and t.endswith(']'):
        return [value(z, names) for z in split(t[1:-1])]
    return maxima.parse(t, names)


def maxima_run(p, seconds=25, probe=None):
    d = p.data
    op = d['op']
    if op not in COMMAND:
        return
    A = to_sympy(d['A'])
    lam = d['lam']
    S = set(A.free_symbols) | ({lam} if lam is not None else set())

    def body(names):
        M = 'matrix(%s)' % ','.join('[%s]' % ','.join(maxima.write(e, names) for e in row) for row in A.tolist())
        if op == 'charpoly':
            return COMMAND[op] % (M, names[lam], M)
        return COMMAND[op] % M
    try:
        line, names = maxima.ask(S, p.conditions + p.assumed, body, probe or {}, seconds - 1)
    except (maxima.NoAnswer, KeyError):
        return
    line = line.strip().strip('"')
    if not line or 'determinant(' in line or 'invert(' in line:
        return
    try:
        r = value(line, names)
        if op == 'eigenvalues':
            vals, mult = r
            r = sp.Tuple(*[sp.Tuple(v, m) for v, m in zip(vals, mult)])
        elif op == 'eigenvectors':
            (vals, mult), vecs = r
            r = sp.Tuple(*[sp.Tuple(v, m, sp.Tuple(*[sp.ImmutableMatrix(w) for w in ws])) for v, m, ws in zip(vals, mult, vecs)])
        elif op == 'nullspace':
            r = sp.Tuple(*[w if isinstance(w, sp.MatrixBase) else sp.ImmutableMatrix(w) for w in r])
        elif op == 'charpoly':
            r = sp.expand(r)
    except Exception:
        return
    yield Answer(r, 'maxima')

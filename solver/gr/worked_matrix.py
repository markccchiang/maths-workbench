"""Worked steps for matrices: row reduction with every row operation, cofactors, rows times columns, powers.

Like gr/worked.py: each route works out its own result, and it is shown only when that result equals the checked answer.
"""
import sympy as sp

from .fns import to_sympy
from .worked import L, node, same

SMALL = 4                                   # largest size written out entry by entry


def par(e):
    e = sp.sympify(e)
    return '\\left(%s\\right)' % L(e) if e.is_Add or e.could_extract_minus_sign() else L(e)


def mat(rows):
    """A matrix of LaTeX strings."""
    return '\\begin{bmatrix}%s\\end{bmatrix}' % ' \\\\ '.join(' & '.join(r) for r in rows)


def show(M):
    M = sp.Matrix(M)
    return mat([[L(M[i, j]) for j in range(M.cols)] for i in range(M.rows)])


def equal(A, B):
    A, B = sp.Matrix(A), sp.Matrix(B)
    return A.shape == B.shape and (A - B).applyfunc(sp.simplify).is_zero_matrix is True


# --- row reduction

def times(m, r):
    """'- m R_r' or '+ m R_r', for subtracting m times row r."""
    neg = sp.sympify(m).could_extract_minus_sign()
    k = -m if neg else m
    return '%s %sR_{%d}' % ('+' if neg else '-', '' if k == 1 else par(k) + ' ', r)


def gauss(M, upto=None):
    """Gauss–Jordan elimination of a matrix of plain numbers, keeping every row operation.
    Returns (groups, R, pivots); a group is (column, operations, matrix after them). upto: pivot only in the first columns."""
    M = sp.Matrix(M)
    rows, cols = M.shape
    r, groups, piv = 0, [], []
    for c in range(cols if upto is None else upto):
        if r >= rows:
            break
        k = next((i for i in range(r, rows) if M[i, c] != 0), None)
        if k is None:
            continue
        ops = []
        if k != r:
            M.row_swap(k, r)
            ops.append('R_{%d} \\leftrightarrow R_{%d}' % (r + 1, k + 1))
        pv = M[r, c]
        if pv != 1:
            M[r, :] = M[r, :] / pv
            ops.append('R_{%d} \\to %s R_{%d}' % (r + 1, par(1 / pv) if 1 / pv != -1 else '-', r + 1))
        for i in range(rows):
            if i != r and M[i, c] != 0:
                m = M[i, c]
                M[i, :] = M[i, :] - m * M[r, :]
                ops.append('R_{%d} \\to R_{%d} %s' % (i + 1, i + 1, times(m, r + 1)))
        piv.append(c)
        if ops:
            groups.append((c, ops, M.copy()))
        r += 1
    return groups, M, piv


def reduce_nodes(M, groups, what='Row-reduce, one pivot column at a time'):
    if not groups:
        return [node('The matrix $%s$ is already in reduced row echelon form' % show(M))]
    return [node('%s, starting from $%s$' % (what, show(M)),
                 [node('Column %d: $%s$, giving $%s$' % (c + 1, ',\\ '.join(ops), show(R))) for c, ops, R in groups])]


# --- the routes

def rank(A, p, v):
    n = A.rows
    if A.free_symbols:
        if not A.is_square or v != n:
            return None
        D = sp.factor(A.det())
        from .present import implied
        if not implied(D**2 > 0, p):
            return None
        return [node('The matrix is square, and its determinant $%s$ is not zero under the conditions, so all $%d$ rows are independent: the rank is $%d$' % (L(D), n, n))], n
    groups, R, piv = gauss(A)
    return reduce_nodes(A, groups) + [node('There %s $%d$ nonzero row%s (one per pivot), so the rank is $%d$' % (
        'is' if len(piv) == 1 else 'are', len(piv), '' if len(piv) == 1 else 's', len(piv)))], sp.Integer(len(piv))


def rref(A, p, v):
    if A.free_symbols:
        return None
    groups, R, piv = gauss(A)
    return reduce_nodes(A, groups) + [node('Each pivot is $1$, with zeros above and below it: $%s$' % show(R))], R


def nullspace(A, p, v):
    if A.free_symbols:
        return None
    groups, R, piv = gauss(A)
    n = A.cols
    free = [j for j in range(n) if j not in piv]
    xs = [sp.Symbol('x_%d' % (j + 1)) for j in range(n)]
    if not free:
        return reduce_nodes(A, groups) + [node('Every column has a pivot, so only $x = 0$ solves $Ax = 0$: the null space has no basis vectors')], sp.Tuple()
    eqs = []
    for i, c in enumerate(piv):
        rest = -sum(R[i, j] * xs[j] for j in free)
        eqs.append('%s = %s' % (L(xs[c]), L(rest)))
    vecs = []
    for j in free:
        v_ = sp.zeros(n, 1)
        v_[j] = 1
        for i, c in enumerate(piv):
            v_[c] = -R[i, j]
        vecs.append(sp.ImmutableMatrix(v_))
    return reduce_nodes(A, groups) + [
        node('Pivots are in column%s $%s$, so $%s$ %s free' % ('' if len(piv) == 1 else 's', ', '.join(str(c + 1) for c in piv),
                                                              ', '.join(L(xs[j]) for j in free), 'is' if len(free) == 1 else 'are')),
        node('The rows say $%s$' % ',\\ '.join(eqs)) if eqs else None,
        node('Set each free variable to $1$ in turn, the others to $0$: $%s$' % ',\\ '.join(show(w) for w in vecs))], sp.Tuple(*vecs)


def trace(A, p, v):
    d = [A[i, i] for i in range(min(A.shape))]
    t = sp.Add(*d)
    s = ' + '.join(par(z) for z in d)
    return [node('Add the entries on the diagonal: $%s = %s$' % (s, L(sp.simplify(t))))], t


def transpose(A, p, v):
    return [node('Row $i$ becomes column $i$: $%s^{T} = %s$' % (show(A), show(A.T)))], A.T


def det_nodes(A):
    """(nodes, value) for a determinant, by the 2x2 rule or cofactors along the row or column with most zeros."""
    n = A.rows
    if n == 1:
        return [], A[0, 0]
    if n == 2:
        D = sp.expand(A.det())
        return [node('Diagonal product minus the other product: $%s \\cdot %s - %s \\cdot %s = %s$' % (
            par(A[0, 0]), par(A[1, 1]), par(A[0, 1]), par(A[1, 0]), L(D)))], D
    zeros = [(sum(1 for j in range(n) if A[i, j] == 0), 'row', i) for i in range(n)] + \
            [(sum(1 for i in range(n) if A[i, j] == 0), 'column', j) for j in range(n)]
    _, kind, k = max(zeros, key=lambda z: (z[0], z[1] == 'row', -z[2]))
    terms, vals = [], []
    for m in range(n):
        i, j = (k, m) if kind == 'row' else (m, k)
        if A[i, j] == 0:
            continue
        minor = A.minor_submatrix(i, j)
        md = sp.expand(minor.det())
        sign = (-1) ** (i + j)
        vals.append(sp.expand(sign * A[i, j] * md))
        terms.append(node('$%s%s \\cdot %s = %s$' % ('-' if sign < 0 else '+', par(A[i, j]),
                                                     show(minor).replace('bmatrix', 'vmatrix'), L(vals[-1]))))
    D = sp.expand(sum(vals))
    where = '%s %d' % (kind, k + 1)
    return [node('Expand along %s (it has the most zeros), with signs $(-1)^{i+j}$' % where, terms),
            node('Add up: $\\det = %s$' % L(sp.simplify(D)))], D


def det(A, p, v):
    return det_nodes(A)


def charpoly(A, p, v):
    lam = p.data['lam']
    n = A.rows
    M = lam * sp.eye(n) - A
    ns, D = det_nodes(M)
    return [node('The characteristic polynomial is $\\det(%s I - A) = \\det %s$' % (L(lam), show(M)), ns)] + \
        ([node('Multiply out: $%s$' % L(sp.expand(D)))] if sp.expand(D) != D else []), sp.expand(D)


def inverse(A, p, v):
    n = A.rows
    if A.free_symbols:
        if n > 3:
            return None
        D = sp.simplify(A.det())
        adj = A.adjugate().applyfunc(sp.simplify)
        inv = (adj / D).applyfunc(sp.simplify)
        return [node('The determinant is $\\det A = %s$, which is not zero, so the inverse exists' % L(D)),
                node('For a $2 \\times 2$ matrix, swap the diagonal, change the sign of the other two entries, and divide by the determinant' if n == 2 else
                     'Each entry of the adjugate is a cofactor: the determinant left after removing one row and one column, with a sign, transposed'),
                node('Adjugate: $\\operatorname{adj} A = %s$' % show(adj)),
                node('So $A^{-1} = \\frac{1}{\\det A} \\operatorname{adj} A = %s$' % show(inv))], inv
    if A.det() == 0:
        return None
    big = A.row_join(sp.eye(n))
    groups, R, piv = gauss(big, upto=n)
    return reduce_nodes(big, groups, 'Write $[A \\mid I]$ and row-reduce until the left half is $I$') + [
        node('The right half is the inverse: $A^{-1} = %s$' % show(R[:, n:]))], R[:, n:]


# --- arithmetic, read again from the text as typed

def product_nodes(A, B):
    """Rows times columns, written out when small."""
    C = A * B
    if max(C.shape) <= 3 and A.cols <= 4 and not (A.free_symbols | B.free_symbols) or A.cols <= 2 and max(C.shape) <= 2:
        sums = [[' + '.join('%s \\cdot %s' % (par(A[i, k]), par(B[k, j])) for k in range(A.cols)) for j in range(C.cols)] for i in range(C.rows)]
        return [node('Multiply rows by columns: $%s %s = %s = %s$' % (show(A), show(B), mat(sums), show(C.applyfunc(sp.simplify))))]
    return [node('Multiply rows by columns: $%s %s = %s$' % (show(A), show(B), show(C.applyfunc(sp.simplify))))]


def power_nodes(A, k):
    """A^k by repeated squaring, for k >= 2."""
    out, have = [], {1: A}
    e = 1
    while 2 * e <= k:
        have[2 * e] = (have[e] * have[e]).applyfunc(sp.simplify)
        out.append(node('$A^{%d} = A^{%d} A^{%d} = %s$' % (2 * e, e, e, show(have[2 * e]))) if e > 1 else
                   node('$A^{2} = A A = %s$' % show(have[2])))
        e *= 2
    if e != k:                                            # combine the binary powers
        parts = [b for b in sorted(have, reverse=True) if b & k]
        R = sp.eye(A.rows)
        for b in parts:
            R = R * have[b]
        out.append(node('$A^{%d} = %s = %s$' % (k, ' '.join('A^{%d}' % b if b > 1 else 'A' for b in parts), show(R.applyfunc(sp.simplify)))))
    return out


def evaluate(A, p, v):
    import re
    from .types.matrix import mexpr, split_top
    from . import plain
    src = p.data['src'].strip()
    terms = split_top(src, '+-')
    ns, vals = [], []

    def piece(t):
        """(value, nodes) of one product of factors."""
        t = t.strip()
        if t.startswith('(') and t.endswith(')') and '[' in t:
            return piece(t[1:-1]) if len(split_top(t[1:-1], '+-')) == 1 else (mexpr(t[1:-1]), [])
        out, steps = None, []
        for _, f in split_top(t, '*'):
            f = f.strip()
            m = re.fullmatch(r'(.*\])\s*\^\s*\(?\s*(-?\d+)\s*\)?', f, re.S)
            if m:
                B, k = sp.Matrix(mexpr(m[1])), int(m[2])
                if k < 0:
                    sub, inv = inverse(B, p, None) or (None, None)
                    if inv is None:
                        return mexpr(t), []
                    steps.append(node('First the inverse', sub))
                    B, k = sp.Matrix(inv), -k
                if k >= 2:
                    steps.append(node('Powers of $A = %s$%s' % (show(B), ' by repeated squaring' if k >= 4 else ''), power_nodes(B, k)))
                val = B ** k if k else sp.eye(B.rows)
            elif f.startswith('['):
                val = sp.Matrix(mexpr(f))
            else:
                val = plain.read(f)
            if out is None:
                out = val
            elif isinstance(out, sp.MatrixBase) and isinstance(val, sp.MatrixBase):
                steps += product_nodes(sp.Matrix(out), sp.Matrix(val))
                out = out * val
            else:
                M, c = (out, val) if isinstance(out, sp.MatrixBase) else (val, out)
                out = (M * c).applyfunc(sp.simplify)
                steps.append(node('Multiply every entry by $%s$: $%s$' % (L(c), show(out))))
        return out, steps

    for sep, t in terms:
        if not t.strip():
            continue
        val, steps = piece(t)
        ns += steps
        vals.append((sep, val))
    total = None
    for sep, val in vals:
        total = val if total is None else (total - val if sep == '-' else total + val)
    if isinstance(v, sp.Basic) and isinstance(total, sp.MatrixBase):       # the answer's letters carry their assumptions
        total = total.xreplace({sp.Symbol(z.name): z for z in v.free_symbols})
    if len(vals) > 1:
        ns.append(node('%s entry by entry: $%s$' % ('Add and subtract' if any(s == '-' for s, _ in vals[1:]) and any(s != '-' for s, _ in vals[1:])
                                                    else 'Subtract' if all(s == '-' for s, _ in vals[1:]) else 'Add', show(total.applyfunc(sp.simplify)))))
    return ns, total


def eigen(A, p, v, op):
    n = A.rows
    lam = sp.Symbol('lambda')
    if not A.is_square or n > 4:
        return None
    cp = sp.factor((A - lam * sp.eye(n)).det())
    rs = sp.roots(sp.Poly(sp.expand(cp), lam))
    rs = dict(sorted(rs.items(), key=lambda q: [sp.re(q[0]).evalf(), sp.im(q[0]).evalf()] if q[0].is_number else [0, 0]))
    if sum(rs.values()) != n:
        return None
    ns = [node('The eigenvalues are the roots of the characteristic polynomial: $\\det(A - \\lambda I) = %s = 0$' % L(cp)),
          node('So $%s$' % ',\\ '.join('\\lambda = %s%s' % (L(k), '\\ (\\text{twice})' if m == 2 else '') for k, m in rs.items()))]
    if op == 'eigenvectors':
        for k in rs:
            B = (A - k * sp.eye(n)).applyfunc(sp.simplify)
            vs = B.nullspace()
            if not vs:
                return None
            ns.append(node('For $\\lambda = %s$, solve $(%s)\\,v = 0$, that is $%s v = 0$: $v = %s$' % (
                L(k), L(sp.Symbol('A') - k * sp.Symbol('I')), show(B), ',\\ '.join(show(w.applyfunc(sp.simplify)) for w in vs))))
    return ns, list(rs)


ROUTES = {'rank': rank, 'rref': rref, 'nullspace': nullspace, 'trace': trace, 'transpose': transpose, 'det': det,
          'charpoly': charpoly, 'inverse': inverse, 'evaluate': evaluate}


def matrix_steps(p, a):
    """Nodes, or None when there is no route or it does not reach the checked answer."""
    from .worked import agrees
    op, A, v = p.data['op'], sp.Matrix(to_sympy(p.data['A'])), a.value
    if op in ('eigenvalues', 'eigenvectors'):
        r = eigen(A, p, v, op)
        if not r:
            return None
        theirs = [z[0] for z in v] if not isinstance(v, dict) else list(v.keys())
        return r[0] if agrees(r[1], theirs) else None
    h = ROUTES.get(op)
    r = h(A, p, v) if h else None
    if not r:
        return None
    ns, mine = r
    ns = [n for n in ns if n]
    if isinstance(v, sp.MatrixBase) or isinstance(mine, sp.MatrixBase):
        ok = isinstance(v, sp.MatrixBase) and isinstance(mine, sp.MatrixBase) and equal(mine, v)
    elif isinstance(v, (sp.Tuple, tuple)):                 # bases of a null space: the same number, spanning the same space
        ok = len(v) == len(mine) and (not mine or sp.Matrix.hstack(*mine, *v).rank(simplify=True) == len(mine) ==
                                      sp.Matrix.hstack(*v).rank(simplify=True))
    else:
        ok = same(mine, v) or sp.simplify(sp.sympify(mine) - v) == 0
    return ns if ok else None

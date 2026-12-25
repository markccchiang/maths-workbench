"""Matrices:  det([[a,1],[2,3]]),  inverse(...),  transpose(...),  rank(...),  rref(...),  nullspace(...),
eigenvalues(...),  eigenvectors(...),  charpoly(..., t),  and plain arithmetic such as  [[1,2],[3,4]]*[[0,1],[1,0]]  or  [[1,1],[0,1]]^5.

Every answer is checked with plain numbers at sample values of the letters, by a method that does not use SymPy
or Maxima: products and inverses with mpmath matrices, A·v = λv for eigenvectors, eigenvalues against the
numerical eigenvalues (multiplicities included), ranks from singular values.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, build
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from .integral import FAIL, _commas, _conditions, _num

DPS = 30
OPS = {'det': 'det', 'determinant': 'det', 'inverse': 'inverse', 'inv': 'inverse', 'transpose': 'transpose', 'rank': 'rank',
       'rref': 'rref', 'nullspace': 'nullspace', 'kernel': 'nullspace', 'eigenvalues': 'eigenvalues', 'eigenvals': 'eigenvalues',
       'eigenvectors': 'eigenvectors', 'eigenvects': 'eigenvectors', 'charpoly': 'charpoly', 'trace': 'trace'}
NOUN = {'det': 'determinant', 'inverse': 'inverse', 'transpose': 'transpose', 'rank': 'rank', 'rref': 'reduced row echelon form',
        'nullspace': 'null space', 'eigenvalues': 'eigenvalues', 'eigenvectors': 'eigenvectors', 'charpoly': 'characteristic polynomial',
        'trace': 'trace', 'evaluate': 'result'}
MAX = 8


# --- reading

def split_top(t, seps):
    """Split t at the characters in seps that are outside brackets; returns [(separator before, piece)]."""
    out, depth, start, sep = [], 0, 0, ''
    for i, ch in enumerate(t):
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif depth == 0 and ch in seps and i > start and t[i - 1] not in '*^/(' and not (ch == '*' and t[i + 1:i + 2] == '*'):
            out.append((sep, t[start:i]))
            sep, start = ch, i + 1
    out.append((sep, t[start:]))
    return out


def literal(t, num=None):
    """A matrix literal: a SymPy matrix, or with num (values of the letters) an mpmath matrix."""
    t = t.strip()
    if not (t.startswith('[') and t.endswith(']')):
        raise Bad('cannot read the matrix %s' % t[:40])
    rows = _commas(t[1:-1])
    if all(r.strip().startswith('[') for r in rows):
        M = [[plain.read(e) for e in _commas(r.strip()[1:-1])] for r in rows]
    else:
        M = [[plain.read(e)] for e in rows]                 # [1,2,3] is a column
    if not M or any(len(r) != len(M[0]) for r in M):
        raise Bad('the rows of a matrix must have the same length')
    if len(M) > MAX or len(M[0]) > MAX:
        raise Bad('matrices up to %d by %d, please' % (MAX, MAX))
    if num is not None:
        return mp.matrix([[at(e.xreplace(num[1]), num[0]) for e in r] for r in M])
    return sp.ImmutableMatrix(M)


def mexpr(t, num=None):
    """A sum of products of matrices and numbers, with integer powers."""
    t = t.strip()
    terms = split_top(t, '+-')
    total = None
    for sep, piece in terms:
        if not piece.strip():
            if sep == '' and len(terms) > 1:
                continue
            raise Bad('cannot read %s' % t[:40])
        v = mterm(piece, num)
        if sep == '-':
            v = -v
        total = v if total is None else total + v
    return total


def mterm(t, num=None):
    out = None
    for sep, piece in split_top(t.strip(), '*'):
        v = mpow(piece, num)
        out = v if out is None else out * v
    return out


def mpow(t, num=None):
    t = t.strip()
    m = re.fullmatch(r'(.*\])\s*\^\s*\(?\s*(-?\d+)\s*\)?', t, re.S)
    if m and abs(int(m[2])) <= 50:
        M = literal(m[1], num) if m[1].lstrip().startswith('[') else mexpr(m[1], num)
        k = int(m[2])
        if num is not None:
            return (mp.inverse(M) ** -k if k < 0 else M ** k) if k else mp.eye(M.rows)
        if k < 0 and (not M.is_square or M.det() == 0):
            raise Bad('this matrix has no inverse')
        return M ** k
    if t.startswith('['):
        return literal(t, num)
    if t.startswith('(') and t.endswith(')') and '[' in t:
        return mexpr(t[1:-1], num)
    e = plain.read(t)
    return at(e.xreplace(num[1]), num[0]) if num is not None else e


def read(t):
    body, words = split_conditions(t)
    if is_latex(body) or '[' not in body:
        return None
    m = re.match(r'\s*([A-Za-z]+)\s*\((.*)\)\s*$', body, re.S)
    if m and m[1].lower() in ('dsolve', 'ode'):
        return None                              # a system of differential equations: gr/types/odes.py
    if m and m[1].lower() in OPS:
        op = OPS[m[1].lower()]
        P = _commas(m[2])
        src = P[0]
        A = mexpr(src)
        lam = plain.read(P[1]) if op == 'charpoly' and len(P) > 1 else sp.Symbol('lambda') if op == 'charpoly' else None
    elif body.lstrip().startswith('[') or body.lstrip().startswith('(') or '[[' in body:
        op, src, lam = 'evaluate', body, None
        A = mexpr(src)
    else:
        return None
    if not isinstance(A, sp.MatrixBase):
        raise Bad('a matrix is needed, written like [[1,2],[3,4]]')
    if op in ('det', 'inverse', 'eigenvalues', 'eigenvectors', 'charpoly', 'trace') and not A.is_square:
        raise Bad('the %s needs a square matrix' % NOUN[op])
    cs, whole = _conditions(words)
    parts = list(A) + [c.lhs + c.rhs for c in cs]
    new, assumed, _ = settle(parts, list(cs), set(whole), lam)
    A = A.xreplace(new)
    if op == 'inverse' and A.det() == 0:
        raise Bad('this matrix has no inverse: its determinant is 0')
    return Problem('matrix', t, dict(op=op, A=sp.ImmutableMatrix(A), lam=lam, src=src, new=new), [new[k] for k in sorted(new, key=str)],
                   [type(c)(c.lhs.xreplace(new), c.rhs.xreplace(new), evaluate=False) for c in cs], assumed)


def show(p):
    d = p.data
    A = sp.latex(d['A'])
    return {'det': r'\det %s', 'inverse': r'%s^{-1}', 'transpose': r'%s^{\mathsf T}', 'rank': r'\operatorname{rank} %s',
            'rref': r'\operatorname{rref} %s', 'nullspace': r'\ker %s', 'eigenvalues': r'\text{eigenvalues of } %s',
            'eigenvectors': r'\text{eigenvectors of } %s', 'charpoly': r'\det\left(%s I - %%s\right)' % sp.latex(d['lam'] or 0),
            'trace': r'\operatorname{tr} %s', 'evaluate': '%s'}[d['op']] % A


# --- answers

def numeric(M, n):
    """A SymPy matrix with numbers for the letters, as an mpmath matrix."""
    return mp.matrix([[mp.mpmathify(build(e)(n)) for e in row] for row in M.tolist()])


def mclose(A, B, tol):
    if A.rows != B.rows or A.cols != B.cols:
        return False
    scale = max([abs(A[i, j]) for i in range(A.rows) for j in range(A.cols)] + [mp.mpf(1)])
    return all(abs(A[i, j] - B[i, j]) <= tol * scale for i in range(A.rows) for j in range(A.cols))


def nrank(M, tol=mp.mpf('1e-20')):
    if M.rows == 0 or M.cols == 0:
        return 0
    s = mp.svd_r(M, compute_uv=False) if all(mp.im(M[i, j]) == 0 for i in range(M.rows) for j in range(M.cols)) else mp.svd_c(M, compute_uv=False)
    top = max(abs(z) for z in s) if len(s) else 0
    return sum(1 for z in s if abs(z) > tol * max(top, 1))


def pairs(v):
    """Eigenvalues as [(value, multiplicity)]: from a Tuple of pairs, a dict or a list of values."""
    if isinstance(v, dict):
        return list(v.items())
    if isinstance(v, (sp.Tuple, tuple, list)):
        out = []
        for z in v:
            if isinstance(z, (sp.Tuple, tuple)) and len(z) == 2:
                out.append((z[0], int(z[1])))
            else:
                out.append((z, 1))
        return out
    raise ValueError('eigenvalues')


class Checker:
    NEEDED = 3

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def points(self, extra=()):
        if not self.p.letters:
            yield {}
            return
        for _ in range(30):
            v = values(self.p.letters, self.conds + list(extra), self.rng, whole=self.ints)
            if v is None:
                return
            yield v

    def check(self, ans, quick=False, dps=DPS):
        self.answer = ans.value
        good = []
        need = 1 if quick or not self.p.letters else self.NEEDED
        for v in self.points(ans.conditions):
            n = _num(v)
            try:
                with mp.workdps(dps), limit(8):
                    bad = self.one(ans.value, n)
            except TimeUp:
                continue
            except (ValueError, IndexError, AttributeError, ZeroDivisionError) + FAIL as z:
                if isinstance(z, ValueError) and str(z).startswith('form:'):
                    return Verdict('no', str(z)[5:])
                continue
            if bad:
                return Verdict('wrong', bad, good)
            good.append((v, None, None))
            if len(good) >= need:
                break
        if len(good) < need:
            return Verdict('no', 'the answer could not be tested with numbers', good)
        return Verdict('yes', '', good)

    def one(self, ans, n):
        """None if the answer passes at these values, else what is wrong."""
        d = self.p.data
        op, A = d['op'], self.direct(n)
        tol = mp.mpf(10) ** (-mp.mp.dps + 8)
        k = A.rows
        if op in ('det', 'trace', 'charpoly', 'rank'):
            if isinstance(ans, sp.MatrixBase):
                raise ValueError('form:the answer should be a single expression')
        if op == 'det':
            want = mp.det(A)
            return None if abs(want - at(ans, n)) <= tol * max(1, abs(want), *[abs(A[i, j]) ** k for i in range(k) for j in range(k)]) else 'the determinant differs'
        if op == 'trace':
            want = sum(A[i, i] for i in range(k))
            return None if abs(want - at(ans, n)) <= tol * max(1, abs(want)) else 'the trace differs'
        if op == 'charpoly':
            lam = d['lam']
            for z in (mp.mpf('0.37'), mp.mpf('-1.3'), mp.mpf('2.9')):
                want = mp.det(z * mp.eye(k) - A)
                got = at(ans, {**n, lam: z})
                if abs(want - got) > tol * max(1, abs(want), abs(z) ** k):
                    return 'the polynomial differs from det(λI − A)'
            return None
        if op == 'rank':
            if not (ans.is_Integer and 0 <= ans <= min(A.rows, A.cols)):
                raise ValueError('form:the rank must be a whole number')
            return None if int(ans) == nrank(A) else 'the rank differs from the numerical rank'
        if op in ('inverse', 'transpose', 'evaluate', 'rref'):
            if not isinstance(ans, sp.MatrixBase):
                raise ValueError('form:the answer should be a matrix')
            B = numeric(ans, n)
            if op == 'inverse':
                return None if mclose(A * B, mp.eye(k), tol * 100) and mclose(B * A, mp.eye(k), tol * 100) else 'the product with the matrix is not the identity'
            if op == 'transpose':
                return None if mclose(A.T, B, tol) else 'the entries differ'
            if op == 'evaluate':
                return None if mclose(A, B, tol * 100) else 'the entries differ from the matrix worked out with numbers'
            # rref: the same rows space, and the form of a reduced row echelon matrix
            if B.rows != A.rows or B.cols != A.cols:
                return 'the size is wrong'
            if not rref_form(ans):
                raise ValueError('form:the answer is not in reduced row echelon form')
            stack = mp.matrix(A.rows * 2, A.cols)
            for i in range(A.rows):
                for j in range(A.cols):
                    stack[i, j], stack[A.rows + i, j] = A[i, j], B[i, j]
            r = nrank(A)
            return None if nrank(B) == r == nrank(stack) else 'the rows do not span the same space'
        if op == 'nullspace':
            V = list(ans) if isinstance(ans, (sp.Tuple, list, tuple)) else [ans]
            if not all(isinstance(z, sp.MatrixBase) and z.shape == (A.cols, 1) for z in V):
                raise ValueError('form:the answer should be a list of column vectors')
            if len(V) != A.cols - nrank(A):
                return 'the null space has dimension %d, not %d' % (A.cols - nrank(A), len(V))
            if not V:
                return None
            M = mp.matrix(A.cols, len(V))
            for j, z in enumerate(V):
                c = numeric(z, n)
                for i in range(A.cols):
                    M[i, j] = c[i]
                if not mclose(A * c, mp.matrix(A.rows, 1), tol * 100):
                    return 'a vector is not sent to 0'
            return None if nrank(M) == len(V) else 'the vectors are not independent'
        if op in ('eigenvalues', 'eigenvectors'):
            E, _ = mp.eig(A)
            if op == 'eigenvalues':
                P = pairs(ans)
            else:
                P = [(z[0], int(z[1])) for z in ans]
            got = []
            for val, m in P:
                got += [at(val, n)] * m
            if len(got) != k:
                return 'the multiplicities add up to %d, not %d' % (len(got), k)
            left = list(E)
            scale = max([abs(z) for z in E] + [1])
            for g in got:
                j = min(range(len(left)), key=lambda i: abs(left[i] - g))
                if abs(left[j] - g) > mp.mpf(10) ** (-mp.mp.dps / (2 * max(1, k // 2))) * scale * 1e3:
                    return 'the eigenvalue %s is not an eigenvalue' % mp.nstr(g, 8)
                left.pop(j)
            if op == 'eigenvectors':
                for val, m, vecs in ans:
                    lam = at(val, n)
                    M = mp.matrix(k, len(vecs))
                    for j, z in enumerate(vecs):
                        c = numeric(z, n)
                        if mp.norm(c) == 0:
                            return 'an eigenvector is zero'
                        if not mclose(A * c, lam * c, tol * 1000):
                            return 'A·v is not λv'
                        for i in range(k):
                            M[i, j] = c[i]
                    if len(vecs) and nrank(M) != len(vecs):
                        return 'the eigenvectors are not independent'
                    if nrank(A - lam * mp.eye(k), mp.mpf('1e-12')) != k - len(vecs):
                        return 'eigenvectors are missing for the eigenvalue %s' % mp.nstr(lam, 8)
            return None
        raise ValueError(op)

    def direct(self, n):
        """The matrix expression worked out with numbers, without SymPy's matrix arithmetic."""
        M = mexpr(self.p.data['src'], (n, self.p.data['new']))
        return M if isinstance(M, mp.matrix) else mp.matrix([[M]])

    def confirm(self, verdict, seconds=8):
        """The same test at 60 digits and new values of the letters; without letters that is no new evidence."""
        if not self.p.letters:
            return verdict
        save = self.rng
        self.rng = random.Random(11)
        try:
            with limit(seconds):
                v = self.check(type('A', (), {'value': self.answer, 'conditions': []})(), dps=60)
        except TimeUp:
            return verdict
        finally:
            self.rng = save
        if v.level == 'yes':
            verdict.level, verdict.second = 'twice', 'the same test at 60 digits with new values of the letters'
        elif v.level == 'wrong':
            verdict.level, verdict.reason = 'no', 'the test at 60 digits disagrees'
        return verdict


def at(e, n):
    return mp.mpmathify(build(sp.sympify(e))(n))


def rref_form(B):
    """Leading ones, zeros above and below them, zero rows last, leading ones moving right."""
    last = -1
    seen_zero = False
    for i in range(B.rows):
        row = [sp.simplify(z) for z in B.row(i)]
        lead = next((j for j, z in enumerate(row) if z != 0), None)
        if lead is None:
            seen_zero = True
            continue
        if seen_zero or lead <= last or row[lead] != 1:
            return False
        if any(sp.simplify(B[r, lead]) != 0 for r in range(B.rows) if r != i):
            return False
        last = lead
    return True


def describe(p, a, v):
    d = p.data
    out = dict(noun=NOUN[d['op']], found='Found')
    if a is not None:
        L = lambda e: sp.latex(e, ln_notation=True)
        val = a.value
        if d['op'] == 'eigenvalues':
            shown = r',\ '.join(L(z) + (r'\ (\times %d)' % m if m > 1 else '') for z, m in pairs(val))
            out['statement'] = r'%s:\quad %s' % (show(p), shown)
        elif d['op'] == 'eigenvectors':
            shown = r';\quad '.join(r'\lambda = %s:\ %s' % (L(z[0]), r',\ '.join(L(w) for w in z[2])) for z in val)
            out['statement'] = r'%s:\quad %s' % (show(p), shown)
        elif d['op'] == 'nullspace':
            out['statement'] = r'%s = \operatorname{span}\left\{%s\right\}' % (show(p), r',\ '.join(L(w) for w in val)) if len(val) else r'%s = \{0\}' % show(p)
    out['check'] = {
        'det': 'The answer equals the determinant worked out with numbers.',
        'inverse': 'The matrix times the answer, and the answer times the matrix, give the identity.',
        'transpose': 'The entries match.', 'trace': 'The answer equals the sum of the diagonal.',
        'rank': 'The answer equals the rank found from singular values.',
        'rref': 'The answer is in reduced row echelon form and its rows span the same space as the matrix’s.',
        'nullspace': 'The matrix sends each vector to zero, the vectors are independent, and there are as many as the null space needs.',
        'eigenvalues': 'The values, counted with their multiplicities, match the eigenvalues worked out numerically.',
        'eigenvectors': 'For each eigenvalue, A·v = λv for every vector given, and none is missing.',
        'charpoly': 'The polynomial equals det(λI − A) at several values of λ.',
        'evaluate': 'The entries match the matrix worked out with numbers.'}[d['op']] + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    out['columns'] = ['Test', '']
    return out


TYPE = register(ProblemType('matrix', read, show, Checker, ['sympy', 'maxima']))

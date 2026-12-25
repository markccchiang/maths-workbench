"""A second, tiny problem type: proves that a new kind of problem plugs in without touching the solver."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpmath as mp
import sympy as sp
from gr import plain, reader
from gr.numeric import fn
from gr.problem import TYPES, Answer, Problem, ProblemType, Verdict


class Check:
    def __init__(self, p):
        self.p = p

    def check(self, a):
        f, x = self.p.data['f'], self.p.data['x']
        S = [(t, mp.diff(fn(f, x), t), fn(a.value, x)(t)) for t in (mp.mpf('.7'), mp.mpf('1.3'))]
        return Verdict('yes' if all(abs(u - v) < 1e-9 * max(1, abs(u)) for _, u, v in S) else 'wrong', samples=S)


def read(t):
    if not t.startswith('diff('):
        return None
    f, x = t[5:-1].rsplit(',', 1)
    return Problem('derivative', t, dict(f=plain.read(f), x=plain.read(x)))


def test():
    T = ProblemType('derivative', read, lambda p: '', Check, [])
    reader.read('int(x, x, 0, 1)')     # loads the real types first
    before = TYPES.get(T.name)
    TYPES[T.name] = T
    try:
        p = reader.read('diff(x^2*sin(x), x)')
        assert p.type == 'derivative'
        c = T.checker(p)
        x = p.data['x']
        assert c.check(Answer(sp.diff(p.data['f'], x), 'x')).level == 'yes'
        assert c.check(Answer(x * sp.sin(x), 'x')).level == 'wrong'
        import gr.types.integral
        assert reader.read('int(x, x, 0, 1)').type == 'integral'
    finally:
        if before is None:          # put back what was there, so later tests see the real type
            del TYPES[T.name]
        else:
            TYPES[T.name] = before


if __name__ == '__main__':
    test()
    print('ok')

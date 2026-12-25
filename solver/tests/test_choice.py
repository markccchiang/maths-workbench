"""Which answer is shown: one that holds everywhere before one that holds on part of the range, and in a readable form."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.present import cost, limited, weight
from gr.problem import Answer
from gr.reader import read


def test():
    p = read('int(1/(5-4*cos(x)), x)')
    x = p.data['x']
    part = Answer(2 * sp.atan(3 * sp.tan(x / 2)) / 3, 'extra', [sp.Abs(x) < sp.pi], 'entry')
    full = Answer(x / 3 + 2 * sp.atan(sp.sin(x) / (2 - sp.cos(x))) / 3, 'sympy')
    assert limited(part, p) and not limited(full, p)
    assert cost(full, p.type, p) < cost(part, p.type, p)
    q = read('int(cos(x)/sqrt(1-4*sin(x)^2), x)')           # real only where the condition holds: not a limit
    x = q.data['x']
    assert not limited(Answer(sp.asin(2 * sp.sin(x)) / 2, 'extra', [4 * sp.sin(x)**2 < 1], 'entry'), q)
    r = 5 + 3 * sp.sqrt(5)
    assert weight(r * sp.log(2)) < weight(sp.log(sp.Pow(2, r, evaluate=False)))
    print('answers that hold everywhere come first')


if __name__ == '__main__':
    test()

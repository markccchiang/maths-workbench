"""Plots: known values, breaks at poles, gaps where a function is not real, and the readable range."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gr.reader import read
from gr.types import plot


def data(t):
    return plot.result(read(t))['plot']


def near(P, i, x):
    pts = [q for r in P['series'][i]['runs'] for q in r]
    return min(pts, key=lambda q: abs(q[0] - x))


def test():
    P = data('plot(sin(x), x, 0, 2*pi)')
    q = near(P, 0, 1.5707963)
    assert abs(q[0] - 1.5707963) < 0.02 and abs(q[1] - 1) < 1e-3, q
    assert len(P['series'][0]['runs']) == 1 and P['y'][0] < -1 < 1 < P['y'][1]
    assert len(data('plot(tan(x), x, -3, 3)')['series'][0]['runs']) == 3            # two poles
    assert len(data('plot(1/x, x)')['series'][0]['runs']) == 2
    P = data('plot(sqrt(x), x, -2, 4)')
    assert min(q[0] for r in P['series'][0]['runs'] for q in r) > -0.05                 # no line where sqrt is not real
    P = data('plot([exp(x), x], x, -1, 1)')
    assert len(P['series']) == 2 and len(P['table']) == 11 and abs(P['table'][5][1] - 1) < 1e-9
    P = data('plot(sin(a*x), x, 0, 3) for a=2')
    assert abs(near(P, 0, 0.785398)[1] - 1) < 1e-3
    print('ok')


if __name__ == '__main__':
    test()

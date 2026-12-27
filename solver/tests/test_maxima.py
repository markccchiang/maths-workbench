"""Maxima's results, questions and numbers. Skipped when Maxima is not installed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr import maxima
from gr.engines import maxima_engine
from gr.reader import read
from gr.types.integral import Checker

EXACT = ['int(exp(-a*x^2)*cos(b*x), x, 0, oo)', 'int(x^(s-1)*exp(-p*x), x, 0, oo)', 'int(1/(x^2+a^2), x, 0, oo)', 'int(x^2*ln(x), x, 0, 1)']
NUMBERS = [('int(sin(3x)/x, x, 0, oo)', sp.pi / 2), ('int(cos(2x)/(1+x^2), x, 0, oo)', sp.pi / 2 * sp.exp(-2)),
           ('int(J(0, x)*exp(-x), x, 0, oo)', 1 / sp.sqrt(2)), ('int(1/sqrt(1-x^2), x, 0, 1)', sp.pi / 2), ('int(exp(-x^2), x, -oo, oo)', sp.sqrt(sp.pi))]


def test():
    if not maxima.PATH:
        print('skipped: no Maxima')
        return
    for q in EXACT:
        p = read(q)
        A = list(maxima_engine.run(p, 15))
        assert A and Checker(p).check(A[0]).level == 'yes', (q, A)
    for q, r in NUMBERS:
        d = read(q).data
        y, e = maxima.number(d['f'], d['x'], d['a'], d['b'], {})
        assert abs(y - sp.N(r)) < 1e-8, (q, y)


CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
from gr import maxima
p = maxima.start(60)
p.stdin.write(b'display2d:false$ for i:1 thru 10^9 do x:i$\\n')
p.stdin.flush()
print(p.pid, flush=True)
time.sleep(120)
"""


def alive(pid):
    import os
    import subprocess
    if maxima.WINDOWS:
        import re
        return bool(re.search(r'\s%d\s' % pid, subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH'], capture_output=True, text=True).stdout))
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                    # a stopped process that nobody has collected yet (as in a container) is gone too
        return open('/proc/%d/stat' % pid).read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return True


def test_orphans():
    """A Maxima whose solver process is killed (as one that ran out of time is) stops too, where the system allows it."""
    import os
    import signal
    import subprocess
    import time
    if not maxima.PATH:
        print('skipped: no Maxima')
        return
    c = subprocess.Popen([sys.executable, '-c', CHILD, str(Path(__file__).resolve().parents[1])], stdout=subprocess.PIPE, text=True)
    pid = int(c.stdout.readline())
    time.sleep(1)
    assert alive(pid), 'Maxima did not start'
    c.kill()
    c.wait()
    end = time.time() + 5
    while alive(pid) and time.time() < end:
        time.sleep(.2)
    left = alive(pid)
    if left:                                # tidy up before saying so
        if maxima.WINDOWS:
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)
        else:
            os.kill(pid, signal.SIGKILL)
    if sys.platform.startswith('linux') or maxima.WINDOWS:
        assert not left, 'Maxima went on after its solver process was killed'
        print('Maxima stops with the solver process that started it')
    else:
        print('Maxima %s after its solver process was killed (on macOS its time limit ends it)' % ('went on' if left else 'stopped'))


if __name__ == '__main__':
    test()
    test_orphans()
    print('ok')

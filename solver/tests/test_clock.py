"""Both ways of keeping a time limit (gr/clock.py): the timer signal, and the timer thread used on Windows."""
import signal
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gr import clock  # noqa: E402
from gr.clock import TimeUp  # noqa: E402


def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))


def stopped(limit, seconds, work):
    start = time.monotonic()
    try:
        with limit(seconds):
            work()
    except TimeUp:
        return time.monotonic() - start
    return None


def swallows():
    # library code that catches everything once: the limit rings again
    try:
        spin(1)
    except BaseException:
        pass
    spin(3)


def test():
    ways = [('signal', clock._by_signal)] if hasattr(signal, 'SIGALRM') else []       # Windows has no timer signal
    for name, limit in ways + [('thread', clock._by_thread)]:
        t = stopped(limit, .3, lambda: spin(3))
        assert t is not None and t < 1.5, (name, 'stopped after', t)
        assert stopped(limit, 2, lambda: spin(.1)) is None, (name, 'stopped work that ended in time')
        t = stopped(limit, .3, swallows)
        assert t is not None and t < 2.5, (name, 'a swallowed TimeUp was not repeated', t)
        # nested: the inner limit ends first, then the outer one still holds
        start = time.monotonic()
        try:
            with limit(1):
                assert stopped(limit, .2, lambda: spin(3)) is not None, name
                spin(3)
        except TimeUp:
            pass
        assert time.monotonic() - start < 2, (name, 'the outer limit was lost')
        # after a limit ends, nothing more arrives
        for _ in range(20):
            stopped(limit, .001, lambda: spin(.01))
        spin(1.5)
        # a limit left open in an unfinished generator still rings, inside the next limit too, in both ways alike
        def answers():
            with limit(.5):
                yield 1
                yield 2
        g = answers()
        next(g)
        assert stopped(limit, 3, lambda: spin(2)) is not None, (name, 'the open limit was lost')
        g.close()
        spin(1.5)
    print('time limits: %s stop' % ' and '.join(n for n, _ in ways + [('thread', 0)]), 'long work, repeat when swallowed, nest, and leave nothing behind')


if __name__ == '__main__':
    test()

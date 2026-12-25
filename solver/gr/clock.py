"""Time limits for one step of work (main thread of a process only)."""
import signal
import time
from contextlib import contextmanager


class TimeUp(BaseException):
    """Not an Exception, so broad 'except Exception' blocks cannot swallow it."""


def _ring(*_):
    raise TimeUp()


@contextmanager
def limit(seconds):
    old = signal.signal(signal.SIGALRM, _ring)
    left, _ = signal.getitimer(signal.ITIMER_REAL)
    start = time.monotonic()
    # the alarm repeats, in case library code swallows the first one
    signal.setitimer(signal.ITIMER_REAL, min(seconds, left) if left else seconds, 1)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        if left:
            signal.setitimer(signal.ITIMER_REAL, max(left - (time.monotonic() - start), .01), 1)

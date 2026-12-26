"""Time limits for one step of work.

With SIGALRM (macOS, Linux) the limit is a timer signal, and works in the main thread of a process only. Without it
(Windows) a timer thread raises TimeUp in the waiting thread; that stops Python code, but not a single long call into C,
which ends first. GR_CLOCK=threads uses the second way everywhere, to test it.
"""
import ctypes
import os
import signal
import threading
import time
from contextlib import contextmanager


class TimeUp(BaseException):
    """Not an Exception, so broad 'except Exception' blocks cannot swallow it."""


def _ring(*_):
    raise TimeUp()


@contextmanager
def _by_signal(seconds):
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


def _raise_in(tid, kind):
    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(kind) if kind else None)


class _Timers:
    """One repeating timer per thread, set and read like signal.setitimer and getitimer: a limit that is never closed
    (in a generator left unfinished) is replaced by the next one, as with the signal, instead of ringing later."""

    def __init__(self):
        self.due, self.wake = {}, threading.Condition()
        threading.Thread(target=self.watch, daemon=True).start()

    def get(self, tid):
        with self.wake:
            d = self.due.get(tid)
            return max(d - time.monotonic(), .001) if d else 0

    def set(self, tid, seconds):
        with self.wake:
            if seconds:
                self.due[tid] = time.monotonic() + seconds
            else:
                self.due.pop(tid, None)
                _raise_in(tid, None)            # one raised but not yet delivered is taken back
            self.wake.notify()

    def watch(self):
        with self.wake:
            while True:
                now = time.monotonic()
                for tid, d in list(self.due.items()):
                    if d <= now:
                        _raise_in(tid, TimeUp)
                        self.due[tid] = now + 1     # it rings again each second, as the signal does
                self.wake.wait(min(self.due.values()) - now if self.due else None)


_timers = None
_start = threading.Lock()


@contextmanager
def _by_thread(seconds):
    global _timers
    with _start:
        _timers = _timers or _Timers()
    tid = threading.get_ident()
    left, start = _timers.get(tid), time.monotonic()
    _timers.set(tid, min(seconds, left) if left else seconds)
    try:
        yield
    finally:
        while True:
            # TimeUp can arrive here too, before the timer is off; then it is turned off again
            try:
                _timers.set(tid, 0)
                break
            except TimeUp:
                pass
        if left:
            _timers.set(tid, max(left - (time.monotonic() - start), .01))


THREADS = not hasattr(signal, 'SIGALRM') or os.environ.get('GR_CLOCK') == 'threads'
limit = _by_thread if THREADS else _by_signal

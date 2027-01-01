"""Run the engines side by side, check what they offer, and keep the best-checked answer."""
import importlib
import inspect
import multiprocessing as mpr
import os
import queue
import sys
import threading
import time

from . import extras
from .clock import TimeUp, limit
from .problem import TYPES
from .types import antiderivative, approx, converges, diffs, domain, domains, everyday, extrema, fourierseries, fouriervalue, inequality, integral, maps, matrix, monotone, multiple, ode, odes, powerseries, series2, shaded, plot, region, stepwise, sums, transform, vector, value  # noqa: F401  (registers the types; value last: it takes what no other kind reads)

ENGINES = {'sympy': 'gr.engines.sympy_engine',
           'maxima': 'gr.engines.maxima_engine', 'trial': 'gr.engines.trial', 'separate': 'gr.engines.separate', 'exact': 'gr.engines.exact', 'reduce': 'gr.engines.reduce',
           'closed': 'gr.engines.closed', 'system': 'gr.engines.system', 'roots': 'gr.engines.roots', 'signs': 'gr.engines.signs',
           'vector': 'gr.engines.vector', 'layers': 'gr.engines.layers', 'turned': 'gr.engines.turned'}
ENGINES.update(extras.ENGINES)                  # the engines of gr/extras/
CTX = mpr.get_context('spawn')


def watch_parent():
    """Leave when the process that started this one is gone."""
    up = mpr.parent_process()                  # not getppid(): the parent may be gone already while this one was loading
    boss = up.pid if up else os.getppid()

    def look():
        while os.getppid() == boss:
            time.sleep(1)
        os._exit(0)
    threading.Thread(target=look, daemon=True).start()


def work(name, inbox, out):
    """Engine process: load, wait for a problem, send answers until done."""
    sys.setrecursionlimit(6000)
    watch_parent()
    try:
        E = importlib.import_module(ENGINES[name])
        getattr(E, 'entries', lambda: None)()
        p, seconds = inbox.get()
        for a in E.run(p, seconds):
            out.put((name, a))
    except Exception as e:
        out.put((name, 'error: %r' % e))
    out.put((name, None))


class Team:
    """Engine processes, loaded and waiting. Used for one problem."""

    def __init__(self, names):
        self.out = CTX.Queue()
        self.inbox = {n: CTX.Queue() for n in names}
        self.P = {n: CTX.Process(target=work, args=(n, self.inbox[n], self.out), daemon=True) for n in names}
        for q in self.P.values():
            q.start()

    def give(self, p, seconds):
        for q in self.inbox.values():
            q.put((p, seconds))

    def only(self, names):
        """Let go of the engines this problem does not use; False when one it needs is missing."""
        if not set(names) <= set(self.P):
            return False
        for n in set(self.P) - set(names):
            self.P.pop(n).kill()
            self.inbox.pop(n)
        return True

    def stop(self):
        for q in self.P.values():
            if q.is_alive():
                q.kill()


PARTLY = 1000           # the cost added to an answer that holds only on part of the range


def second(checker, v, left):
    """The second check, given no more than the time the problem has left, so that a slow machine gets the checked answer
    rather than none. Its own default is the most it is given."""
    q = inspect.signature(checker.confirm).parameters.get('seconds')
    if q is None or not isinstance(q.default, (int, float)):
        return checker.confirm(v)
    return checker.confirm(v, seconds=min(q.default, max(left, 2)))


def best_first(old, new):
    rank = {'twice': 3, 'yes': 2, 'partial': 1, 'no': 0}
    return old is None or rank.get(new[1].level, -1) > rank.get(old[1].level, -1)


def solve(p, seconds=30, engines=None, confirm=True, team=None, patience=0, cost=None, whole=True):
    """Returns {answer, verdict, numbers, tried, seconds, diverges, trouble, checker}.

    With patience, wait that many seconds after the first checked answer and return the one of lowest cost.
    While every checked answer holds only on part of the range, wait four times as long.
    whole: when the answer holds only under a condition the problem did not give, solve the rest too (scope.joined).
    """
    if 'inner' in p.data:                           # a line or surface integral: an ordinary integral once it is written out
        from .types.vector import finish
        return finish(p, solve(p.data['inner'], seconds, engines, confirm, team, patience, cost, whole))
    if 'halves' in p.data:                          # a Fourier transform for every real k, from its two halves
        from .types.transform import both
        return both(p, lambda q: solve(q, seconds, engines, confirm, team if q is p.data['halves'][0] else None, patience, cost, whole))
    t0 = time.time()
    kind = TYPES[p.type]
    if p.type in ('ode', 'odes'):                   # where the solution can be calculated, a formula is not worth half a minute
        from .numsolve import ready
        seconds = min(seconds, ready(p) or seconds)
    checker = kind.checker(p)
    team = team or Team(engines or kind.engines)
    team.give(p, seconds)
    out, P = team.out, team.P
    best, tried, seen, good, first = None, 0, set(), [], 0
    narrowing = 0
    ample = False                               # is there a checked answer that holds everywhere?
    open_ = set(P)
    try:
        if not checker.prepare() and checker.divergent == len(checker.done) > 0:
            open_.clear()                       # no finite value exists, so there is nothing to look for
        while open_ and time.time() - t0 < seconds + 4 and not (good and time.time() - first > (patience if ample else 4 * patience)):
            try:
                name, a = out.get(timeout=.25)
            except queue.Empty:
                for n in list(open_):
                    if not P[n].is_alive() and out.empty():
                        open_.discard(n)
                continue
            if a is None:
                open_.discard(name)
                continue
            if isinstance(a, str):
                continue
            k = (a.value, tuple(a.conditions)) + ((str(a.steps),) if p.type in ('multiple', 'region') else ())       # the same value by another route is of interest there
            if k in seen:
                continue
            seen.add(k)
            tried += 1
            if good:                                    # a later answer is of use only if checked within the wait that is left
                try:
                    with limit(max(first + (patience if ample else 4 * patience) - time.time(), .5)):
                        v = checker.check(a)
                except TimeUp:
                    continue
            else:
                v = checker.check(a)
            if v.level == 'no' and hasattr(checker, 'repaired'):
                a, v = checker.repaired(a) or (a, v)
            if v.level == 'wrong' and confirm and not good and narrowing < 2 and p.letters and len(v.samples) > 1:
                narrowing += 1                          # right at some values of the letters: perhaps right under a condition
                from .scope import narrowed
                b = narrowed(p, a, checker)
                if b is not None and (b.value, tuple(b.conditions)) not in seen:
                    seen.add((b.value, tuple(b.conditions)))
                    w = checker.check(b)
                    if w.level == 'yes':
                        a, v = b, w
                        v.note = 'The condition was found by comparing the answer with numbers at many values of the letters.'
            if v.level == 'yes':
                if confirm:
                    v = second(checker, v, seconds + 4 - (time.time() - t0))
                if v.level in ('yes', 'twice'):
                    first = first or time.time()
                    good.append((a, v))
                    ample = ample or not cost or cost(a) < PARTLY
                    if not patience:
                        break
                    continue
            if v.level == 'no' and best_first(best, (a, v)):
                best = (a, v)
    finally:
        team.stop()
    if good:
        best = min(good, key=lambda g: cost(g[0])) if cost and len(good) > 1 else good[0]
    if good and confirm:
        from .scope import agreed
        best = agreed(p, best[0], best[1], checker, sorted(good, key=lambda g: cost(g[0])) if cost else good)
    numbers = checker.prepare()
    if not good and hasattr(checker, 'last'):
        numbers = checker.last(numbers)
    out = dict(good=good, answer=best and best[0], verdict=best and best[1], numbers=numbers, tried=tried,
               seconds=time.time() - t0, diverges=checker.divergent > 0 and not numbers, trouble=checker.trouble[-1:] if not numbers else [], checker=checker)
    if good and confirm and whole:
        from .scope import joined
        out = joined(p, out, lambda q, s: solve(q, s, engines, confirm, None, patience, cost, False))
    return out

"""Choose test values for the letters in a formula."""
import re
import time

import mpmath as mp
import sympy as sp

from .numeric import CannotEvaluate, cond


def is_whole(name):
    return bool(re.match(r'^[mnkl]$', name))


SPREADS = (1, 3, sp.Rational(1, 3))


def spread_values(syms, conds, rng, whole, i):
    """The i-th sample for a check: the letters' scale goes round 1, 3, 1/3, so that a few samples cannot all
    be small (an answer wrong only for larger letters would pass); a random scale where the conditions rule
    out this one."""
    return values(syms, conds, rng, whole=whole, tries=150, spread=SPREADS[i % 3]) or values(syms, conds, rng, whole=whole)


LARGE, SMALL = sp.Rational(3, 2), sp.Rational(1, 2)


def unseen(syms, whole, seen, side):
    """The letters that had no large (or no small) value in any sample seen. Whole letters need a large one only."""
    if side == 'large':
        return [s for s in syms if not any(abs(v[s]) >= (3 if s in whole else LARGE) for v in seen)]
    return [s for s in syms if s not in whole and not any(abs(v[s]) <= SMALL for v in seen)]


def aimed(syms, conds, rng, whole, good, known=(), seconds=3, letters=None, again=3):
    """Extra samples, so that every letter has had a large and a small value where the conditions allow: an answer
    wrong only for a > 6/5, say, must meet such an a. `good` (tuples that start with a sample) is read as it grows;
    `known` samples are used first, as their reference values are calculated already. `letters`: the ones to cover."""
    end = time.monotonic() + seconds
    letters = list(syms if letters is None else letters)
    left = lambda side: unseen(letters, whole, [g[0] for g in good], side)
    for side in ('large', 'small'):
        for v in known:
            has = unseen(letters, whole, [v], side)
            if any(s not in has for s in left(side)):
                yield v
        rest = left(side)
        for aim in [rest] * (len(rest) > 1) + [[s] for s in rest]:          # all at once, then one by one
            for _ in range(again):                                          # a sample may fall where nothing can be compared
                if time.monotonic() > end:
                    return
                if not any(s in aim for s in left(side)):
                    break
                v = values(syms, conds, rng, whole=whole, tries=150, aim={s: side for s in aim})
                if v is None:
                    break
                yield v


def signed(syms, conds, rng, whole, good, again=4):
    """Extra samples, so that everything that may be negative has had both signs where the conditions allow: 3x^2 is the
    derivative of |x|^3 at every positive x, and three random samples are often all positive."""
    for s in syms:
        if s.is_positive or s.is_negative or s.is_nonnegative:
            continue
        for side in (sp.Gt, sp.Lt):
            for _ in range(again):
                if any(side(g[0][s], 0) == True for g in good if s in g[0]):           # noqa: E712
                    break
                v = values(syms, list(conds) + [side(s, 0, evaluate=False)], rng, whole=whole, tries=120)
                if v is None:
                    break
                yield v


def spanned(syms, conds, rng, whole, good, parts=4, again=3):
    """Extra samples, so that every letter has met each part of the range its conditions allow: a sum that changes
    formula at a = 2 pi, for 0 < a < 4 pi, must meet an a beyond 2 pi; a real, both signs and sizes up to 9. Sides without
    a bound stop at 9. `good` (tuples that start with a sample) is read as it grows."""
    syms = sorted(syms, key=str)
    tests = []
    for c in conds:
        try:
            tests.append((c.free_symbols, cond(c)))
        except CannotEvaluate:
            pass
    for s in syms:
        if ((s in whole) if whole is not None else is_whole(s.name)) or s.is_integer:
            continue
        own = [t for f, t in tests if f == {s}]
        sign = (lambda z: z > 0) if s.is_positive else (lambda z: z >= 0) if s.is_nonnegative else (lambda z: z < 0) if s.is_negative else (lambda z: True)
        grid = []
        for j in range(-400, 401):                          # -20 ... 20 in steps of 1/20
            z = mp.mpf(j) / 20
            try:
                if sign(z) and all(t({s: z}) for t in own):
                    grid.append(j)
            except (CannotEvaluate, TypeError, ValueError, ZeroDivisionError):
                continue
        if not grid:
            continue
        lo = -180 if grid[0] == -400 else grid[0]
        hi = 180 if grid[-1] == 400 else grid[-1]
        if hi <= lo:
            continue
        edges = [lo + (hi - lo) * i / parts for i in range(parts + 1)]
        for e0, e1 in zip(edges, edges[1:]):
            inside = [j for j in grid if e0 < j < e1]
            if not inside:
                continue
            if any(s in g[0] and e0 / 20 < g[0][s] < e1 / 20 for g in good):
                continue
            for _ in range(again):
                v = values([q for q in syms if q != s], conds, rng, whole=whole, tries=120) if len(syms) > 1 else {}
                if v is None:
                    break
                v[s] = sp.Rational(rng.choice(inside) * 101 + rng.randint(-40, 40), 2020)
                try:
                    n = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
                    if not all(t(n) for f, t in tests if f <= set(n)):
                        continue
                except (CannotEvaluate, TypeError, ValueError, ZeroDivisionError):
                    continue
                yield v
                if any(s in g[0] and e0 / 20 < g[0][s] < e1 / 20 for g in good):
                    break


def rounds(draw, good, need, more):
    """(sample, False) from draw until `need` are good, then (sample, True) from more()."""
    for v in draw:
        yield v, False
        if len(good) >= need:
            break
    if len(good) >= need:
        for v in more():
            yield v, True


def values(syms, conds, rng, whole=None, tries=500, spread=None, aim={}):
    """Exact values satisfying every condition, or None. `whole` lists letters that must be integers; `aim` says
    which letters must be 'large' or 'small'."""
    syms = sorted(syms, key=str)
    tests = []
    for c in conds:
        if not c.free_symbols <= set(syms):
            continue
        try:
            tests.append(cond(c))
        except CannotEvaluate:
            pass
    for t in range(tries):
        size = spread or rng.choice((1, 1, 1, sp.Rational(1, 3), 3))
        v = {}
        for s in syms:
            if (s in whole) if whole is not None else is_whole(s.name):
                v[s] = sp.Integer(rng.randint(3, 6) if s in aim else rng.randint(0 if t > 60 else 1, 4 if t < 200 else 7))
            else:
                z = sp.Rational(rng.randint(17, 293), 101) * (rng.choice((1, sp.Rational(1, 3), sp.Rational(1, 3), 3)) if aim else size)
                if s in aim:
                    z = sp.Rational(rng.randint(152, 606), 101) if aim[s] == 'large' else sp.Rational(rng.randint(13, 50), 101)
                if (t > 80 or s.is_real and s.is_positive is None) and rng.random() < .35:
                    z = -z
                v[s] = z
        try:
            n = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
            if all(c(n) for c in tests):
                return v
        except (CannotEvaluate, TypeError, ValueError, ZeroDivisionError):
            continue
    return None

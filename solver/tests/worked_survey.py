"""How often an answer comes with worked steps, by kind of problem.   worked_survey.py [--part dev|final] [SET ...]

Solves each outside problem set (both halves, or only the one given: the final half was never used to tune the
worked steps, so it gives the honest figure) as the server does: the best checked answer, tidied, then the
worked steps. Answers of extra engines (gr/extras/) are counted apart: they show where they come from instead."""
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gr import extras  # noqa: E402

SETS = ['outside', 'outside-indefinite', 'outside-sums', 'outside-transforms', 'outside-everyday', 'outside-ode', 'outside-matrix']


def one(job):
    import warnings
    warnings.filterwarnings('ignore')
    sys.setrecursionlimit(6000)
    from gr.present import KEEP, cost, tidy
    from gr.solve import solve
    from gr.worked import worked
    text, p = job
    r = solve(p, 30, patience=2, cost=lambda a: cost(a, p.type, p))
    a, v = r['answer'], r['verdict']
    if not (v and v.level in ('yes', 'twice')):
        return text, p.type, 'unsolved', 0
    if p.type not in KEEP:
        a = tidy(a, r['checker'])
    t = time.time()
    ns = worked(p, a)
    if a.engine in extras.ENGINES:
        return text, p.type, 'extra+' if ns else 'extra', time.time() - t
    return text, p.type, 'steps' if ns else 'none', time.time() - t


def main():
    from run_solving import problems
    args = sys.argv[1:]
    parts = ('dev', 'final')
    if '--part' in args:
        i = args.index('--part')
        parts = (args[i + 1],)
        del args[i:i + 2]
    sets = args or SETS
    jobs = [(text, p) for s in sets for part in parts for text, p, _ in problems(s, part)]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for row in ex.map(one, jobs):
            rows.append(row)
    kinds = sorted({k for _, k, _, _ in rows})
    print('%-12s %7s %13s %11s %9s' % ('kind', 'solved', 'extra (steps)', 'with steps', 'without'))
    for k in kinds:
        c = Counter(w for _, kk, w, _ in rows if kk == k)
        tb = c['extra'] + c['extra+']
        solved = tb + c['steps'] + c['none']
        print('%-12s %7d %13s %11s %9d' % (k, solved, '%d (%d)' % (tb, c['extra+']), '%d/%d' % (c['steps'], c['steps'] + c['none']), c['none']))
    c = Counter(w for _, _, w, _ in rows)
    tb = c['extra'] + c['extra+']
    print('all: %d solved, %d from extra engines (%d of them also with worked steps), %d of the other %d with worked steps; slowest steps %.1fs' % (
        tb + c['steps'] + c['none'], tb, c['extra+'], c['steps'], c['steps'] + c['none'], max(s for *_, s in rows)))
    print('without steps:')
    for text, k, w, _ in rows:
        if w == 'none':
            print('  %-10s %s' % (k, text[:100]))


if __name__ == '__main__':
    main()

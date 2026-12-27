"""Scores tests/outside-numeric.txt: differential equations that have to be calculated.   run_numeric.py [first few]"""
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def one(line):
    """(outcome, problem, what came out, seconds): outcome is right, formula (right, and a formula was found), WRONG, or missed."""
    warnings.filterwarnings('ignore')
    import sympy as sp
    from gr.present import cost, result
    from gr.reader import read
    from gr.solve import solve
    text, want = line.split(' => ')
    t0 = time.time()
    try:
        p = read(text)
        r = solve(p, 30, patience=2, cost=lambda a: cost(a, p.type, p))
        out = result(p, r)
    except Exception as e:
        return 'missed', text, repr(e), time.time() - t0
    took = time.time() - t0
    if out['state'] == 'solved':
        v = r['answer'].value
        end = p.data.get('span', (None, None))[1]
        if want in ('none',) or want.startswith('infinity') or end is None:
            return 'LOOK', text, str(v)[:200], took
        got = [complex(sp.N(e.subs(p.data['x'], sp.nsimplify(end)))).real for e in (v if isinstance(v, (tuple, sp.Tuple, sp.MatrixBase)) else [v])]
    elif out['state'] == 'numeric':
        words = ' '.join(out['words'])
        if want == 'none':
            return 'WRONG', text, words, took
        if want.startswith('infinity'):
            m = re.search(r'reaches infinity near \w = ([-\d.]+\d)', words)
            ok = m and abs(float(m[1]) - float(want.split()[1])) < 2e-3 * abs(float(want.split()[1]))
            return 'right' if ok else 'WRONG' if m else 'missed', text, words, took
        row, end = out['plot']['table'][-1], p.data['span'][1]
        if abs(row[0] - end) > 1e-6 * abs(end):
            return 'missed', text, words, took
        got = row[1:]
    else:
        return 'right' if want == 'none' else 'missed', text, out.get('reason', ''), took
    ref = [float(z) for z in want.split(', ')]
    ok = len(got) == len(ref) and all(abs(g - w) < 1e-5 * max(abs(w), 1e-4 * max(map(abs, ref))) for g, w in zip(got, ref))
    return ('right' if out['state'] == 'numeric' else 'formula') if ok else 'WRONG', text, '%s against %s' % (got, want), took


def main(k=None):
    L = [l[6:].strip() for l in (HERE / 'outside-numeric.txt').read_text(encoding='utf-8').splitlines() if l.startswith('final ')][:k]
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(one, L))
    for o, t, s, sec in R:
        print('%-8s %5.1fs  %s%s' % (o, sec, t, '' if o in ('right', 'formula') else '\n            ' + s), flush=True)
    print('%d problems: %d right (%d with a formula), %d wrong, %d missed' % (len(R), sum(r[0] in ('right', 'formula') for r in R), sum(r[0] == 'formula' for r in R),
                                                                               sum(r[0] == 'WRONG' for r in R), sum(r[0] in ('missed', 'LOOK') for r in R)))
    return R


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)

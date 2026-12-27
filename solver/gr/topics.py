"""The topic pages: reads topics/**/*.txt, tests every formula, solves every command, and writes web/topics.js
(what lists and search need) and one file in web/topics/ for each page, which the site loads when the page is opened.

    python -m gr.topics              test everything and write the pages
    python -m gr.topics --check      only say whether web/topics.js belongs to the texts as they are

The format is told in topics/README.md. Nothing is written when anything fails.
"""
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from . import formulas as F
from .paths import ROOT

TEXTS, OUT, PAGES = ROOT / 'topics', ROOT / 'web/topics.js', ROOT / 'web/topics'
FOUND = ('k', 'text', 'items', 'name', 'title', 'words', 'note', 'tex')      # what search needs of a block
HEAD = {'id', 'title', 'group', 'order', 'short', 'words', 'keys'}
FORMULAS = ('functions', 'identity', 'value', 'coordinates', 'integral', 'rule', 'extremum')
BLOCKS = {**{k: {'name', 'try', 'note', 'words', 'fails'} for k in FORMULAS}, 'example': {'title', 'note'}, 'picture': {'note'}, 'exercise': {'title', 'with', 'ask', 'hint', 'pick'}}
MANY = 5                                                   # versions of each exercise
KEEP = ('read', 'kind', 'state', 'statement', 'answer', 'level', 'check', 'conditions', 'more', 'worked', 'plot', 'note', 'noun', 'words', 'second', 'parts', 'corners', 'area', 'tables', 'checked')
START = re.compile(r'(%s):\s*(.*)' % '|'.join(BLOCKS))


class Mistake(Exception):
    """Something wrong in the text of a page."""


def parse(text, where=''):
    """One page as {id, title, ..., sections: [{title, blocks: [...]}]}. Each block is {k: 'p' | 'list' | identity | ..., ...}."""
    page, at = dict(sections=[]), None                 # at: the block that indented lines belong to
    for n, line in enumerate(text.split('\n'), 1):
        bad = lambda why: Mistake('%s line %d: %s' % (where, n, why))
        if line.startswith('## '):
            page['sections'].append(dict(title=line[3:].strip(), blocks=[]))
            at = None
            continue
        if not page['sections']:
            if line.strip():
                k, _, v = line.partition(':')
                if k not in HEAD or k in page or not v.strip():
                    raise bad('expected one of %s, each once' % ', '.join(sorted(HEAD)))
                page[k] = v.strip()
            continue
        B = page['sections'][-1]['blocks']
        m = START.match(line)
        if not line.strip():
            at = None
        elif m:
            at = dict(k=m[1], text=m[2].strip())
            B.append(at)
        elif line.startswith('  ') and at and at['k'] in BLOCKS:
            k, _, v = line.strip().partition(':')
            if k not in BLOCKS[at['k']] or k in at or not v.strip():
                raise bad('%s may have %s, each once' % (at['k'], ', '.join(sorted(BLOCKS[at['k']]))))
            at[k] = v.strip()
        elif at and at['k'] in BLOCKS:
            raise bad('this line belongs to nothing; leave an empty line before a paragraph')
        elif line.startswith('- '):
            if not at or at['k'] != 'list':
                at = dict(k='list', items=[])
                B.append(at)
            at['items'].append(line[2:].strip())
        elif at and at['k'] == 'list':
            at['items'][-1] += ' ' + line.strip()
        elif at:
            at['text'] += ' ' + line.strip()
        else:
            at = dict(k='p', text=line.strip())
            B.append(at)
    lost = {'id', 'title', 'group', 'order', 'short'} - set(page)
    if lost:
        raise Mistake('%s: %s is missing' % (where, ', '.join(sorted(lost))))
    if not re.fullmatch(r'[a-z0-9-]+', page['id']):
        raise Mistake('%s: the id may have small letters, digits and hyphens only' % where)
    page['order'] = int(page['order'])
    for b in blocks(page):
        if b['k'] in FORMULAS and 'name' not in b:
            raise Mistake('%s: the formula %s needs a name' % (where, b['text']))
        if b['k'] in ('example', 'exercise') and 'title' not in b:
            raise Mistake('%s: the %s %s needs a title' % (where, b['k'], b['text']))
        if b['k'] == 'exercise':
            if 'hint' not in b or b.get('pick') not in (None, 'value', 'radius', 'mean', 'a', 'b'):
                raise Mistake('%s: the exercise %s needs a hint, and pick can only be value, radius, mean, a or b' % (where, b['title']))
            b['versions'] = versions(b, where)
    return page


def versions(b, where=''):
    """Random problems from a pattern: {a} in the text stands for a number, and  with: a = 1..4; b = -3..3  says which (never 0)."""
    R = {}
    for q in filter(None, (q.strip() for q in b.get('with', '').split(';'))):
        m = re.fullmatch(r'([a-z]) = (-?\d+)\.\.(-?\d+)', q)
        if not m:
            raise Mistake('%s: cannot read  with: %s' % (where, q))
        R[m[1]] = [n for n in range(int(m[2]), int(m[3]) + 1) if n]
    if set(re.findall(r'\{(\w+)\}', b['text'])) != set(R):
        raise Mistake('%s: the letters in braces and those after "with:" are not the same in  %s' % (where, b['text']))
    rng, out = random.Random(b['text']), []
    for _ in range(200):
        n = {k: rng.choice(v) for k, v in R.items()}
        t = re.sub(r'\{(\w+)\}', lambda m: str(n[m[1]]) if n[m[1]] > 0 else '(%d)' % n[m[1]], b['text'])
        if t not in out:
            out.append(t)
        if len(out) == MANY:
            return out
    raise Mistake('%s: fewer than %d different problems from  %s' % (where, MANY, b['text']))


CHOICES = {'absolutely': 'Converges absolutely', 'conditionally': 'Converges conditionally', 'diverges': 'Diverges'}


EQUILIBRIA = {'stable node': 'Stable node', 'unstable node': 'Unstable node', 'stable spiral': 'Stable spiral', 'unstable spiral': 'Unstable spiral', 'saddle': 'Saddle point', 'centre': 'Centre'}


def asked_for(b, r):
    """What a reader has to type: {right, letters, free}, or None when it cannot be compared."""
    right, free = r.get('plain') or '', r.get('noun') == 'potential' or r.get('kind') == 'indefinite'
    if b.get('pick') == 'value':                       # of the only largest or smallest value
        m = re.fullmatch(r'[^;]*?(?:minimum|maximum|smallest value|largest value) (\S+) at [^;]*', right)
        right = m[1] if m else ''
    if r.get('kind') == 'converges':
        if b.get('pick') == 'radius':
            right = r['radius']
        elif right.split()[-1] in CHOICES:
            return dict(right=right.split()[-1], letters=[], choices=CHOICES)
    if r.get('kind') == 'fourierseries' and b.get('pick') in ('mean', 'a', 'b'):
        V = right.split('; ')
        if len(V) > 3:                                 # coefficients of their own: the formula alone is not the answer
            return None
        right, free = V[('mean', 'a', 'b').index(b['pick'])], False
        return dict(right=right, letters=sorted(set(re.findall('[A-Za-z]+', right)) - {'pi', 'sin', 'cos', 'exp', 'sinh', 'cosh', 'E', 'log', 'sqrt'}) or (['n'] if b['pick'] != 'mean' else []))
    if r.get('kind') == 'map' and 'plot' in r:         # a phase portrait with one equilibrium: its kind
        M = r['plot']['marks']
        return dict(right=M[0]['k'], letters=[], choices=EQUILIBRIA) if len(M) == 1 and M[0]['k'] in EQUILIBRIA else None
    if not right or right[0] == '[' or re.search('infinity|oo|zoo|nan|I\\b|[A-Za-z]{2,} [a-z]', right):
        return None
    known = {'pi', 'E', 'Abs', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'asin', 'acos', 'atan', 'asinh', 'acosh', 'atanh'}
    names = set(re.findall('[A-Za-z]+', b['text'])) & {'x', 'y', 'z', 'r', 'theta', 'phi', 'u', 'v', 'w', 't'}
    more = set(re.findall('[A-Za-z]+', right)) - known
    return dict(right=right, letters=sorted(names | more), **(dict(free=True) if free else {}))


def blocks(page):
    return [b for s in page['sections'] for b in s['blocks']]


def prose(page):
    """Every piece of running text of a page."""
    return [page['short']] + [t for b in blocks(page) for t in b.get('items', []) + [b.get(k) for k in ('note', 'name', 'title', 'ask', 'hint')] + ([b['text']] if b['k'] == 'p' else []) if t]


def files():
    return sorted(TEXTS.rglob('*.txt'))


def pages():
    P = [parse(f.read_text(encoding='utf-8'), f.name) for f in files()]
    ids = [p['id'] for p in P]
    for p in P:
        if ids.count(p['id']) > 1:
            raise Mistake('two pages have the id %s' % p['id'])
        for t in prose(p):
            for i in re.findall(r'\[\[([^\]]+)\]\]', t):
                if i not in ids:
                    raise Mistake('%s: there is no page %s' % (p['id'], i))
            if t.count('$') % 2 or t.count('`') % 2 or t.count('**') % 2:
                raise Mistake('%s: a $, ` or ** has no partner in  %s' % (p['id'], t[:80]))
    return sorted(P, key=lambda p: (p['group'], p['order']))


def formulas():
    """(kind, text, fails) of every formula on the pages."""
    return [(b['k'], b['text'], b.get('fails')) for p in pages() for b in blocks(p) if b['k'] in FORMULAS]


def stamp(only=None):
    """A mark for the texts of all pages, or of one."""
    h = hashlib.sha256()
    for f in files():
        if only and not re.search(r'^id: %s$' % only, f.read_text(encoding='utf-8'), re.M):
            continue
        h.update(f.name.encode() + f.read_bytes().replace(b'\r\n', b'\n'))          # the same with Windows line ends, as git may write them there
    return h.hexdigest()[:16]


def solved(text):
    """What the Solver page would show for a command."""
    from .server import LIMIT, Helper, runner_process
    h = Helper(runner_process)
    try:
        r = h.ask(text, LIMIT + 60) or dict(error='no answer in time')
        uncited(r.get('worked') or [])
        return r
    finally:
        h.stop()


def uncited(ns):
    """The pages are in the open edition too, which has no table: no step names an entry of it."""
    for n in ns:
        n.pop('e', None)
        uncited(n['s'])


def fine(r):
    return r.get('state') in ('plot', 'region', 'diverges', 'numeric') or r.get('state') == 'solved' and r['level'] in ('yes', 'twice')


def build(say=print):
    """(pages with everything tested and worked out, what went wrong)."""
    P, wrong = pages(), []
    for p in P:
        n = 0
        for b in blocks(p):
            if b['k'] in FORMULAS:
                n += 1
                try:
                    b['tex'], b['when'] = F.test(b['k'], b['text'], b.get('fails'))
                except Exception as e:                        # also what SymPy or the reader raises: the page must not be written
                    wrong.append('%s: %s' % (p['id'], e))
        say(p['id'], '%d formulas tested' % n)
    asked = list(dict.fromkeys([t for p in P for b in blocks(p) for t in [b.get('try'), b['text'] if b['k'] in ('example', 'picture') else None] if t] +
                               [t for p in P for b in blocks(p) for t in b.get('versions', [])] +
                               [t for p in P for q in prose(p) for t in re.findall(r'`([^`]+)`', q)]))
    with ThreadPoolExecutor(3) as pool:
        got = dict(zip(asked, pool.map(solved, asked)))
    got.update({t: solved(t) for t, r in got.items() if not fine(r)})        # three at a time a slow machine can run out of time: once more alone
    for t, r in got.items():
        if not fine(r):
            wrong.append('not solved: %s  (%s)' % (t, r.get('error') or r.get('state')))
    say(len(asked), 'commands solved')
    for p in P:
        for b in blocks(p):
            if b['k'] in ('example', 'picture'):
                b['result'] = {k: v for k, v in got[b['text']].items() if k in KEEP and v not in (None, [], '')}
            if b['k'] == 'exercise':
                for i, t in enumerate(b['versions']):
                    r, v = got[t], asked_for(b, got[t])
                    if not v or not r.get('worked'):
                        wrong.append('%s: the answer of the exercise %s cannot be used: %s' % (p['id'], t, r.get('plain') if r.get('worked') else 'no steps'))
                        continue
                    b['versions'][i] = dict(text=t, **v, **{k: r[k] for k in ('read', 'statement', 'worked', 'more') if r.get(k)})
            if b['k'] == 'picture' and 'plot' not in b['result']:
                wrong.append('%s: no picture from %s' % (p['id'], b['text']))
    return P, wrong


def light(p):
    """A page without what only its own file needs: answers, steps and pictures."""
    return {**p, 'sections': [dict(title=s['title'], blocks=[{k: v for k, v in b.items() if k in FOUND} for b in s['blocks']]) for s in p['sections']]}


def write(P):
    note, pack = '// Made by solver/gr/topics.py from topics/. Do not change it by hand. ', lambda q: json.dumps(q, ensure_ascii=False, separators=(',', ':'))
    PAGES.mkdir(exist_ok=True)
    for f in PAGES.glob('*.js'):
        if f.stem not in {p['id'] for p in P}:
            f.unlink()
    for p in P:
        (PAGES / (p['id'] + '.js')).write_text('%s%s\nTopics.page(%s);\n' % (note, stamp(p['id']), pack(p)), encoding='utf-8')
    OUT.write_text('%s%s\nTopics.data(%s);\n' % (note, stamp(), pack([light(p) for p in P])), encoding='utf-8')


def written():
    """The pages as they were written."""
    return [json.loads(re.search(r'Topics\.page\((.*)\);\n$', f.read_text(encoding='utf-8'), re.S)[1]) for f in sorted(PAGES.glob('*.js'))]


def current():
    """Do the written files belong to the texts as they are?"""
    ids = [p['id'] for p in pages()]
    return OUT.exists() and stamp() in OUT.read_text(encoding='utf-8')[:200] and sorted(f.stem for f in PAGES.glob('*.js')) == sorted(ids) and all(stamp(i) in (PAGES / (i + '.js')).read_text(encoding='utf-8')[:200] for i in ids)


def main():
    if '--check' in sys.argv:
        if not current():
            sys.exit('web/topics.js is out of date. Run:  python -m gr.topics')
        return print('web/topics.js is up to date')
    P, wrong = build()
    if wrong:
        sys.exit('NOT WRITTEN:\n  ' + '\n  '.join(wrong))
    write(P)
    print('written: %d pages, %d kB, and %d kB for lists and search' % (len(P), sum(f.stat().st_size for f in PAGES.glob('*.js')) // 1000, OUT.stat().st_size // 1000))


if __name__ == '__main__':
    try:
        main()
    except Mistake as e:
        sys.exit(str(e))

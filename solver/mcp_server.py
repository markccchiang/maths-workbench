"""The solver as a tool for an AI assistant, over the Model Context Protocol (MCP):   solver/.venv/bin/python solver/mcp_server.py

The assistant's program starts this and talks to it through stdin and stdout, one JSON-RPC message per line. No network
port is opened and nothing is fetched. Each problem is solved as on the Solver page: in a fresh process, with the same
time limit, at most two at a time. The assistant sees the problems and answers, and may send them to its own servers.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

NAME, VERSION = 'maths-workbench', '0.2.0'
PROTOCOLS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')     # newest first
WAIT = 0.2

LEVELS = {'twice': 'checked twice: the answer agreed with two separate numerical calculations',
          'yes': 'checked: the answer agreed with one numerical calculation',
          'partial': 'partly checked: only some of the answer could be tested with numbers'}

ABOUT = """Solves a maths problem and checks the answer with numbers. Use it instead of working out integrals, sums, \
transforms, limits, derivatives, differential equations, equations, inequalities, matrices and vector calculus by hand, \
and to check an answer.

Type one problem, as plain text, LaTeX or simple words. Letters stand for constants; give conditions after "for". Examples:
  int(x^2*exp(-x), x, 0, oo)          int(1/(a+b*cos(x)), x, 0, 2*pi) for a>b, b>0
  int(x^2*sin(x), x)                  \\int_0^\\infty e^{-x^2}\\,dx
  int(x^2+y^2, [x,y], x^2+y^2<1)      integral of sin(ax)/x from 0 to infinity, a real
  sum(1/k^4, k, 1, oo)                converges((-1)^k/sqrt(k), k, 1, oo)
  diff(x^x, x)                        limit((1+a/x)^x, x, oo)          taylor(tan(x), x, 0, 7)
  laplace(t^2*sin(w*t), t, s)         ilaplace(1/(s^2+2*s+5), s, t)    fourier(exp(-a*x^2), x, k)
  dsolve(y'' + y = 0, y(x), y(0)=1, y'(0)=0)                           dsolve(y' = x*y^2, y(x))
  solve(x^2-5*x+6=0, x)               x+y=10, x-y=2                    x^2-3*x+2>0
  det([[a,b],[c,d]])                  eigenvectors([[2,1],[1,2]])      rref([[1,2,3],[4,5,6]])
  grad(x^2*y+y^3)                     curl([x*y, y*z, z*x])            flux([x^3, y^3, z^3], x^2+y^2+z^2<1)
  extrema(x^2+y^2-2*x)                domain(sqrt(3-x), x)             fourierseries(x, x, -pi, pi)
  zeta(3)                             value(sin(x)/x, x=1/2)           simplify(sin(x)^2+cos(x)^2)

The reply says how the problem was read, the answer with the conditions it holds under, how well it was checked, and \
the steps where there are any. An answer is given only when it passed a numerical check; otherwise the reply says why \
there is none, and may give numbers instead. Tell the user how well an answer was checked. Pictures (plot, field, \
contour) are not returned: the user can open them in the app. A problem takes up to about a minute."""


def lines(worked, depth=0):
    """The steps, a tree of {t: text, s: [steps]}, as indented lines."""
    out = []
    for i, n in enumerate(worked or []):
        out.append('  ' * depth + ('%d. ' % (i + 1) if depth == 0 else '- ') + n.get('t', ''))
        out += lines(n.get('s'), depth + 1)
    return out


def values(plot, most=11):
    """A few points of each curve of a numerical solution."""
    out = []
    for s in (plot or {}).get('series', []):
        pts = [p for run in s.get('runs', []) for p in run]
        if not pts:
            continue
        step = max(1, (len(pts) - 1) // (most - 1))
        keep = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
        out.append('%s at %s' % (s.get('plain') or s.get('label', 'value'), ', '.join('%s: %.6g' % (_g(x), y) for x, y in keep)))
    return out


def _g(x):
    return '%.6g' % x


def words(r):
    """The result of the Solver page, in words for the assistant."""
    if 'error' in r:
        return 'Not solved: %s.' % r['error']
    out = []
    if r.get('read'):
        out.append('Read as (LaTeX): %s' % r['read'])
    for k, say in (('given', 'Given'), ('assumed', 'Assumed'), ('fixed', 'Fixed'), ('whole', 'Taken over the whole range')):
        if r.get(k):
            out.append('%s: %s' % (say, '; '.join(map(str, r[k]))))
    s = r.get('state')
    if s == 'solved':
        out.append('Answer: %s' % r.get('plain', ''))
        out.append('Answer (LaTeX): %s' % r.get('answer', ''))
        if r.get('statement'):
            out.append('In full (LaTeX): %s' % r['statement'])
        if r.get('conditions'):
            out.append('Holds when (LaTeX): %s' % '; '.join(r['conditions']))
        if r.get('check'):                                  # the solver's own account of the check
            out.append('Check: %s. %s' % (LEVELS.get(r.get('level'), r.get('level', '')).split(':')[0], r['check']))
        else:
            out.append('Check: %s%s.' % (LEVELS.get(r.get('level'), r.get('level', '')), ' (the second by %s)' % r['second'] if r.get('second') and r.get('level') == 'twice' else ''))
        for c in r.get('cases') or []:
            out.append('When %s: %s' % (c.get('when', ''), c.get('text', '')))
        if r.get('also'):
            out.append('Also: %s, when (LaTeX) %s' % (r['also'].get('entry', ''), '; '.join(r['also'].get('conditions', []))))
        if r.get('entries'):
            out.append('From: %s' % ', '.join(r['entries']))
        samples = r.get('samples') or []
        if samples and 'integral' in samples[0] and 'answer' in samples[0]:
            out.append('Numbers compared: ' + '; '.join('%s%s vs answer %s' % (q['at'] + ': ' if q.get('at') else '', q['integral'], q['answer']) for q in samples[:4]))
        steps = lines(r.get('worked'))
        if steps:
            out.append('Steps (LaTeX between $ signs):')
            out += steps
    elif s == 'numeric':
        out.append('No formula for the solution was found; it was solved numerically.')
        out += [w for w in r.get('words') or [] if isinstance(w, str)]
        out += values(r.get('plot'))
    elif s == 'number':
        out.append('No formula was found%s. Its value, worked out numerically:' % (' (%s)' % r['reason'] if r.get('reason') else ''))
        out += ['  %s%s' % (q['at'] + ': ' if q.get('at') else '', q['integral']) for q in r.get('samples') or []]
    elif s == 'diverges':
        out.append('It diverges: it has no finite value%s.' % (' (%s)' % r['reason'] if r.get('reason') else ''))
    elif s in ('plot', 'region'):
        out.append('This is a picture, which this tool does not return. The user can open it in the app\'s Solver page.')
    else:
        out.append('No answer was found%s.' % (': %s' % r['reason'] if r.get('reason') else ''))
        if r.get('unchecked'):
            out.append('An answer was found but did not pass the check (%s), so it should not be relied on (LaTeX): %s' % (r.get('why') or 'not checked', r['unchecked']))
    if r.get('note') and s != 'numeric':                    # the constants of a formula that was not found
        out.append('Note: %s' % r['note'])
    return '\n'.join(out)


class Server:
    def __init__(self, send):
        from gr.server import Desk
        self.send, self.desk, self.lock, self.running, self.protocol = send, Desk(), threading.Lock(), {}, PROTOCOLS[0]
        self.cancelled = set()

    def reply(self, i, result=None, error=None):
        with self.lock:
            self.send(dict(jsonrpc='2.0', id=i, **(dict(error=error) if error else dict(result=result))))

    def handle(self, m):
        if not isinstance(m, dict) or m.get('jsonrpc') != '2.0' or not isinstance(m.get('method'), str):
            if isinstance(m, dict) and 'method' not in m and ('result' in m or 'error' in m):
                return                                          # a reply to a request of ours: we send none
            return self.reply(m.get('id') if isinstance(m, dict) else None, error=dict(code=-32600, message='invalid request'))
        i, method, params = m.get('id'), m['method'], m.get('params') or {}
        if not isinstance(params, dict):
            params = {}
        if 'id' not in m:                                       # a notification: no reply
            if method == 'notifications/cancelled':
                k = self.running.get(str(params.get('requestId')))
                if k:
                    self.cancelled.add(str(params.get('requestId')))      # a cancelled request gets no reply
                    self.desk.cancel(k)
            return
        if method == 'initialize':
            asked = params.get('protocolVersion')
            self.protocol = asked if asked in PROTOCOLS else PROTOCOLS[0]
            from gr.server import edition
            e = edition()
            return self.reply(i, dict(protocolVersion=self.protocol, capabilities=dict(tools=dict(listChanged=False)),
                                      serverInfo=dict(name=NAME, title='Maths Workbench', version=VERSION),
                                      instructions='A maths solver on this computer (%s edition) that checks every answer with numbers. Call solve with one problem at a time.' % e['edition']))
        if method == 'ping':
            return self.reply(i, {})
        if method == 'tools/list':
            return self.reply(i, dict(tools=[dict(
                name='solve', title='Solve a maths problem', description=ABOUT,
                inputSchema=dict(type='object', properties=dict(problem=dict(type='string', description='One problem, for example int(x^2*exp(-x), x, 0, oo)')),
                                 required=['problem'], additionalProperties=False),
                annotations=dict(title='Solve a maths problem', readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))]))
        if method == 'tools/call':
            name, args = params.get('name'), params.get('arguments') or {}
            if name != 'solve':
                return self.reply(i, error=dict(code=-32602, message='unknown tool: %s' % name))
            text = args.get('problem') if isinstance(args, dict) else None
            if not isinstance(text, str) or not text.strip():
                return self.reply(i, self.content('Not solved: no problem was given.', None, True))
            threading.Thread(target=self.solve, args=(i, text), daemon=True).start()
            return
        return self.reply(i, error=dict(code=-32601, message='unknown method: %s' % method))

    def content(self, text, data, failed):
        out = dict(content=[dict(type='text', text=text)], isError=failed)
        if data is not None and self.protocol >= '2025-06-18':
            out['structuredContent'] = data
        return out

    def solve(self, i, text):
        try:
            k = self.desk.start(text).get('id')
            r = None
            if k:
                self.running[str(i)] = k
                while True:
                    j = self.desk.job(k)
                    if j.get('done') or 'error' in j:
                        r = j.get('result') or dict(error=j.get('error', 'no result'))
                        break
                    time.sleep(WAIT)
            else:
                r = dict(error='too many problems are waiting; please try again in a moment')
            if str(i) not in self.cancelled:                        # the numbers of a picture are left out, not its values in words
                self.reply(i, self.content(words(r), {a: b for a, b in r.items() if a not in ('plot', 'code', 'checked')}, 'error' in r))
        except Exception as e:
            self.reply(i, self.content('Not solved: something went wrong (%s).' % type(e).__name__, None, True))
        finally:
            self.running.pop(str(i), None)
            self.cancelled.discard(str(i))


def main():
    out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')        # the messages go here, and nothing else does:
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())           # anything printed, here or in the solver's processes, goes to stderr
    sys.stdout = sys.stderr
    inp = os.fdopen(os.dup(sys.stdin.fileno()), 'rb')         # and the messages come from here: the solver's processes get an empty stdin,
    nul = os.open(os.devnull, os.O_RDONLY)                      # as on Windows a process given the pipe that is being read hangs as it starts
    os.dup2(nul, sys.stdin.fileno())
    os.close(nul)
    if sys.platform == 'win32':                                 # the handles that new processes are given
        import ctypes
        import msvcrt
        for n, fd in ((-10, 0), (-11, 1)):                      # STD_INPUT_HANDLE, STD_OUTPUT_HANDLE
            ctypes.windll.kernel32.SetStdHandle(n, msvcrt.get_osfhandle(fd))
    import warnings
    warnings.filterwarnings('ignore')

    def send(m):
        out.write(json.dumps(m, ensure_ascii=False).encode() + b'\n')
        out.flush()
    s = Server(send)
    try:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except ValueError:
                s.reply(None, error=dict(code=-32700, message='not JSON'))
                continue
            for one in (m if isinstance(m, list) else [m]):
                s.handle(one)
    finally:
        s.desk.close()


if __name__ == '__main__':
    main()

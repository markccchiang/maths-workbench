"""A small web server for this computer only: the site plus the solver."""
import hashlib
import json
import multiprocessing as mpr
import os
import secrets
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / 'web'
CTX = mpr.get_context('spawn')
LIMIT = 30                      # seconds per problem
MOST = 2                        # problems at the same time
QUEUE = 6                       # problems that may wait for a turn


def stamp():
    """A fingerprint of the solver's code as it is on disk now."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).resolve().parent.rglob('*.py')):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def reader_process(conn):
    """Reads problems for the live preview."""
    from .latex import Bad
    from .present import problem
    from .reader import read
    from .solve import watch_parent
    watch_parent()
    sys.setrecursionlimit(3000)
    conn.send('ready')
    while True:
        text = conn.recv()
        try:
            conn.send(problem(read(text)))
        except Bad as e:
            conn.send(dict(error=str(e)))
        except Exception:
            conn.send(dict(error='this could not be read'))


def runner_process(conn):
    """Solves one problem. Its engines are loaded before the problem arrives."""
    import warnings
    warnings.filterwarnings('ignore')
    from .latex import Bad
    from .present import KEEP, cost, result, tidy
    from .problem import TYPES
    from .reader import read
    from .solve import Team, solve, watch_parent
    watch_parent()
    sys.setrecursionlimit(6000)
    team = Team(TYPES['integral'].engines)
    text = conn.recv()
    try:
        p = read(text)
        if p.type in ('plot', 'shaded', 'map', 'stepwise'):
            from .types import maps, plot, shaded, stepwise
            team.stop()
            team = None
            conn.send(dict(plot=plot, shaded=shaded, map=maps, stepwise=stepwise)[p.type].result(p))
            return
        q = p.data.get('inner', p)
        if not team.only(TYPES[q.type].engines):
            team.stop()
            team = None
        r = solve(p, LIMIT, team=team, patience=2, cost=lambda a: cost(a, p.type, p))
        if r['verdict'] and r['verdict'].level in ('yes', 'twice') and q.type not in KEEP and 'halves' not in p.data:
            r['answer'] = tidy(r['answer'], r['checker'])
        conn.send(result(p, r))
    except Bad as e:
        conn.send(dict(error=str(e)))
    except Exception as e:
        conn.send(dict(error='something went wrong: %s' % type(e).__name__))
    finally:
        if team:
            team.stop()


class Helper:
    """A process and the pipe to it."""

    def __init__(self, target):
        self.conn, far = CTX.Pipe()
        self.p = CTX.Process(target=target, args=(far,))
        self.p.start()
        far.close()
        self.ready = False
        self.stopping = threading.Lock()

    def loaded(self, seconds):
        """Wait until the process has said that it is ready; the time for an answer counts from then."""
        if not self.ready and self.conn.poll(seconds):
            self.ready = self.conn.recv() == 'ready'
        return self.ready

    def ask(self, text, seconds):
        self.conn.send(text)
        return self.conn.recv() if self.conn.poll(seconds) else None

    def stop(self):
        """Safe to call twice and from two threads at once: closing the desk and the end of a problem may both stop one helper."""
        with self.stopping:
            if self.p.is_alive():
                self.p.kill()
            self.p.join(1)
            if not self.conn.closed:
                self.conn.close()


class Desk:
    """Hands problems to helpers and keeps the results until they are fetched."""

    def __init__(self):
        self.lock, self.read_lock, self.jobs, self.closed, self.order = threading.Lock(), threading.Lock(), {}, False, 0
        self.reader, self.spare = Helper(reader_process), Helper(runner_process)

    def read(self, text):
        with self.read_lock:
            try:
                r = self.reader.loaded(90) and self.reader.ask(text, 8)      # the very first start compiles everything
            except (EOFError, OSError):
                r = None
            if not r:
                self.reader.stop()
                self.reader = Helper(reader_process)
                r = dict(error='this is too large to read')
            return r

    def start(self, text):
        """Queue a problem; it starts as soon as fewer than MOST are running."""
        with self.lock:
            for k in [k for k, j in self.jobs.items() if time.time() - j['t'] > 600 and j['result'] is not None]:
                del self.jobs[k]
            if sum(j['state'] == 'waiting' for j in self.jobs.values()) >= QUEUE:
                return dict(error='too many problems are waiting; please try again in a moment')
            k = secrets.token_hex(8)
            self.order += 1                                   # the clock can give two jobs the same time on Windows
            self.jobs[k] = dict(t=time.time(), n=self.order, run=None, text=text, state='waiting', helper=None, result=None)
        self.pump()
        return dict(id=k)

    def pump(self):
        """Start waiting problems, oldest first, while there is room."""
        while True:
            with self.lock:
                if self.closed or sum(j['state'] == 'running' for j in self.jobs.values()) >= MOST:
                    return
                waiting = sorted((j for j in self.jobs.values() if j['state'] == 'waiting'), key=lambda j: j['n'])
                if not waiting:
                    return
                job = waiting[0]
                helper, self.spare = self.spare, Helper(runner_process)
                job.update(state='running', helper=helper, run=time.time())
            threading.Thread(target=self.follow, args=(job,), daemon=True).start()

    def follow(self, job):
        helper = job['helper']
        try:
            r = helper.ask(job['text'], LIMIT + 45)
        except (EOFError, OSError):
            r = None
        with self.lock:
            job['result'] = job['result'] or r or dict(error='the solver stopped before it finished')
            job['state'] = 'done'
        helper.stop()
        self.pump()

    def job(self, k):
        j = self.jobs.get(k)
        if j is None:
            return dict(error='unknown problem')
        if j['state'] == 'waiting':
            place = 1 + sum(1 for o in self.jobs.values() if o['state'] == 'waiting' and o['n'] < j['n'])
            return dict(done=False, waiting=place, seconds=0)
        return dict(done=j['result'] is not None, seconds=round(time.time() - (j['run'] or j['t']), 1), **(dict(result=j['result']) if j['result'] else {}))

    def busy(self):
        return sum(j['result'] is None for j in list(self.jobs.values()))

    def cancel(self, k):
        with self.lock:
            j = self.jobs.get(k)
            if not j or j['result'] is not None:
                return dict(ok=True)
            j['result'] = dict(error='stopped')
            was, j['state'] = j['state'], 'done'           # its place is free at once, not when its process has gone
            if was == 'waiting':
                return dict(ok=True)
        if j['helper'].p.is_alive():
            j['helper'].p.kill()
        self.pump()
        return dict(ok=True)

    def close(self):
        """Stop every helper. Nothing starts after this: a problem that ends would otherwise start the next one in line,
        with a new helper that keeps the program from ending."""
        with self.lock:
            self.closed = True
            for j in self.jobs.values():
                j.update(state='done', result=j['result'] or dict(error='stopped'))
            helpers = [self.reader, self.spare] + [j['helper'] for j in self.jobs.values() if j['helper']]
        for h in helpers:
            try:
                h.stop()
            except Exception:
                pass


def edition():
    """Which edition this is, and the extra engines it has (see gr/extras/). Anything built on the solver, such as a
    tool for an AI assistant, can say so instead of guessing."""
    from . import extras
    return dict(edition=extras.EDITION, extras=extras.names())


def handler(desk, port, code=None, stop=None):
    code = code or stamp()
    own = {'127.0.0.1:%d' % port, 'localhost:%d' % port}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(WEB), **k)

        def log_message(self, *a):
            pass

        def allowed(self):
            """Only pages served from here may use the solver, whatever other sites the browser has open."""
            o = self.headers.get('Origin')
            return self.headers.get('Host') in own and (o is None or o.split('://')[-1] in own)

        def reply(self, data, code=200):
            b = json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if not self.allowed():
                return self.reply(dict(error='not allowed'), 403)
            if self.path == '/api/ping':
                return self.reply(dict(ok=True, code=code, stale=stamp() != code, busy=desk.busy(), **edition()))
            if self.path.startswith('/api/job/'):
                return self.reply(desk.job(self.path[9:]))
            return super().do_GET()

        def do_HEAD(self):
            if self.allowed():
                super().do_HEAD()

        def list_directory(self, path):
            self.send_error(404)

        def end_headers(self):
            self.send_header('X-Content-Type-Options', 'nosniff')
            super().end_headers()

        def do_POST(self):
            n = int(self.headers.get('Content-Length') or 0)
            if not self.allowed() or self.headers.get('Content-Type') != 'application/json' or n > 10000:
                return self.reply(dict(error='not allowed'), 403)
            try:
                d = json.loads(self.rfile.read(n))
                text = d.get('text', '')
                if not isinstance(text, str):
                    raise ValueError
            except (ValueError, AttributeError):
                return self.reply(dict(error='bad request'), 400)
            if self.path == '/api/read':
                return self.reply(desk.read(text))
            if self.path == '/api/solve':
                return self.reply(desk.start(text))
            if self.path == '/api/cancel':
                return self.reply(desk.cancel(str(d.get('id'))))
            if self.path == '/api/stop' and stop:
                self.reply(dict(ok=True))
                threading.Thread(target=stop, daemon=True).start()     # not from here: the server waits for this request
                return
            return self.reply(dict(error='not found'), 404)
    return Handler


def ask(q, path, post=False):
    """What a solver on port q of this computer answers, or None."""
    r = urllib.request.Request('http://127.0.0.1:%d%s' % (q, path), b'{}' if post else None, {'Content-Type': 'application/json'})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=2) as a:
            d = json.loads(a.read(10000))
        return d if isinstance(d, dict) and d.get('ok') is True else None
    except (OSError, ValueError):
        return None


def already(ports, code, question=input, tty=None):
    """Look for solvers that are running. Returns the port of one with this very code, after offering to stop older ones."""
    tty = sys.stdin.isatty() if tty is None else tty
    for q in ports:
        r = ask(q, '/api/ping')
        if r is None:
            continue
        if r.get('code') == code:
            return q
        at = 'http://127.0.0.1:%d' % q
        if 'code' not in r:                     # from before solvers could be asked to stop
            print('An older solver is running at %s. To stop it, press Control-C in its Terminal window.' % at)
            continue
        print('A solver with older code is running at %s%s.' % (at, ', and is working on a problem' if r.get('busy') else ''))
        if tty and question('Stop it and use the new one? [Y/n] ').strip().lower() in ('', 'y', 'yes'):
            ask(q, '/api/stop', post=True)
            end = time.time() + 8
            while ask(q, '/api/ping') and time.time() < end:
                time.sleep(.2)
        else:
            print('It is left running.')
    return None


def main(port=8765, browser=True, host='127.0.0.1'):
    """host: the address to listen on. Only inside a container, whose port is published on 127.0.0.1 alone, should it be
    0.0.0.0: then the container's own network can reach it, and through it only this computer."""
    from . import extras
    for h in extras.hooks('ready'):                 # what an extra engine needs made first
        why = h()
        if why:
            sys.exit(why)
    code = stamp()
    if browser:
        q = already(range(port, port + 20), code)
        if q:
            url = 'http://127.0.0.1:%d/#solve' % q
            print('The solver is already running at %s\nThis window can be closed.' % url, flush=True)
            webbrowser.open(url)
            return
    for q in range(port, port + 20):
        try:
            S = ThreadingHTTPServer((host, q), SimpleHTTPRequestHandler)
            break
        except OSError:
            continue
    else:
        sys.exit('No free port was found.')
    S.daemon_threads = True
    desk = Desk()
    S.RequestHandlerClass = handler(desk, q, code, S.shutdown)
    url = 'http://127.0.0.1:%d/#solve' % q
    print('Solver running at %s\nPress Control-C or close this window to stop.' % url, flush=True)
    if host != '127.0.0.1':
        print('It listens on %s, not only on this computer: this is meant for a container whose port is published on '
              '127.0.0.1 alone, as in docker run -p 127.0.0.1:%d:%d.' % (host, q, q), flush=True)
    if browser:
        webbrowser.open(url)
    try:
        S.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        desk.close()
        os._exit(0)

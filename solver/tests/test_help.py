"""Every example on the Help page (web/help.js) is read and solved, with a checked answer or a plot."""
import http.client
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKERS = 2                         # the server solves at most two problems at once
sys.path.insert(0, str(HERE.parent))


def examples():
    return [t for t in subprocess.run(['node', str(HERE / 'help_examples.js')], capture_output=True, text=True, check=True).stdout.split('\n') if t]


def main():
    if (HERE.parents[1] / 'converter/archsvg.mjs').exists():          # the open edition has no docs/architecture
        r = subprocess.run(['node', str(HERE.parents[1] / 'converter/archsvg.mjs'), '--check'], capture_output=True, text=True)
        assert r.returncode == 0, 'the diagrams in docs/architecture are out of date: run  node converter/archsvg.mjs\n' + r.stdout
        r = subprocess.run(['node', str(HERE.parents[1] / 'converter/commands_doc.mjs'), '--check'], capture_output=True, text=True)
        assert r.returncode == 0, 'docs/commands.md is out of date: run  node converter/commands_doc.mjs\n' + r.stdout + r.stderr
    from gr import server
    S = ThreadingHTTPServer(('127.0.0.1', 0), None)
    port, desk = S.server_address[1], server.Desk()
    S.RequestHandlerClass = server.handler(desk, port)
    threading.Thread(target=S.serve_forever, daemon=True).start()

    def ask(method, path, data=None):
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
        c.request(method, path, None if data is None else json.dumps(data), {'Content-Type': 'application/json'})
        return json.loads(c.getresponse().read())

    def solve(t):
        r = ask('POST', '/api/solve', dict(text=t))
        if 'id' not in r:
            return t, r
        while True:
            j = ask('GET', '/api/job/' + r['id'])
            if j['done']:
                return t, j['result']
            time.sleep(.3)

    ex = examples()
    assert len(ex) >= 40, len(ex)
    out = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for t, r in pool.map(solve, ex):
            out.append((t, r))
            print('%-8s %s' % (r.get('level') or r.get('state') or r.get('error'), t), flush=True)
    bad = [(t, r.get('error') or r.get('state'), r.get('level')) for t, r in out
           if not (r.get('state') in ('plot', 'numeric', 'region') or r.get('state') == 'solved' and r.get('level') in ('yes', 'twice'))]
    for b in bad:
        print('NOT SOLVED', b)
    S.shutdown()
    desk.close()
    print(len(ex) - len(bad), 'of', len(ex), 'help examples solved')
    assert not bad


if __name__ == '__main__':
    main()

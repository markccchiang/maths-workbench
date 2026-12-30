"""The local server: preview, solving, stopping, bad input and refused requests."""
import http.client
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from gr import server
    S = ThreadingHTTPServer(('127.0.0.1', 0), None)
    port, desk = S.server_address[1], server.Desk()
    S.RequestHandlerClass = server.handler(desk, port)
    threading.Thread(target=S.serve_forever, daemon=True).start()

    def ask(method, path, data=None, **head):
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=90)
        c.request(method, path, None if data is None else json.dumps(data), {'Content-Type': 'application/json', **head})
        r = c.getresponse()
        b = r.read()
        return r.status, json.loads(b) if 'json' in (r.getheader('Content-Type') or '') else b

    def solve(t):
        k = ask('POST', '/api/solve', dict(text=t))[1]['id']
        while True:
            j = ask('GET', '/api/job/' + k)[1]
            if j['done']:
                return j['result']
            time.sleep(.2)
    try:
        r = ask('GET', '/api/ping')[1]
        from gr import extras
        assert r == {'ok': True, 'code': server.stamp(), 'stale': False, 'busy': 0, 'edition': extras.EDITION, 'extras': extras.names()}, r
        assert ask('POST', '/api/stop', {}, Origin='http://example.com')[0] == 403      # no other site may stop it
        assert server.already([port], server.stamp()) == port                           # found, and not started twice
        assert server.already([port], 'newer code', tty=False) is None and server.ask(port, '/api/ping')  # never stopped unasked
        assert server.already([port], 'newer code', lambda q: 'n', tty=True) is None and server.ask(port, '/api/ping')
        assert ask('POST', '/api/read', dict(text='int(x^2, x, 0, a)'))[1]['assumed'] == ['a > 0']
        for bad in ['', 'int(x^2, x, 0', 'int(9^9^9^9, x, 0, 1)', 'int(__import__("os"), x, 0, 1)', 'int(foo(x),x,0,1)', '(' * 900, 'int(' + '(' * 900 + 'x' + ')' * 900 + ', x, 0, 1)',
                    'int((10^9)!*x, x, 0, 1)', 'int((x+1)^1999*(x+2)^1999, x, 0, 1) for', '\\int', '\\frac{', 'hello', '∫∫∫']:
            r = ask('POST', '/api/read', dict(text=bad))
            assert r[0] == 200 and (r[1].get('error') or r[1].get('read')), (bad, r)
        r = solve('int(x*J(0,x)*exp(-p*x^2), x, 0, oo)')
        assert r['state'] == 'solved' and r['level'] == 'twice', r
        assert solve('int(1/(x-1), x, 0, 2)')['state'] == 'diverges'
        r = solve('int(x*exp(-a*x), x)')
        assert r['state'] == 'solved' and r['kind'] == 'indefinite' and r['level'] == 'twice', r
        r = solve('sum(1/k^2, k, 1, oo)')
        assert r['state'] == 'solved' and r['kind'] == 'sum' and r['answer'] == '\\frac{\\pi^{2}}{6}', r
        assert r['code'] == {'sympy': 'from sympy import *\nanswer = pi**2/6', 'maxima': 'answer: %pi**2/6;'}, r['code']
        import subprocess
        from gr.maxima import PATH
        if PATH:                    # the Maxima code is still offered without Maxima, but can only be run with it
            out = subprocess.run([PATH, '--very-quiet', '--batch-string=' + r['code']['maxima'] + ' print(float(answer))$'], capture_output=True, text=True, timeout=60,
                                 stdin=subprocess.DEVNULL, start_new_session=sys.platform != 'win32').stdout    # its questions never on a terminal
            assert '1.6449340668' in out, out
        env = {}
        exec(r['code']['sympy'], env)
        assert env['answer'] == env['pi'] ** 2 / 6
        assert solve('sum(1/k, k, 1, oo)')['state'] == 'diverges'
        r = solve('laplace(t^2*exp(-a*t), t, s)')
        assert r['state'] == 'solved' and r['kind'] == 'transform' and r['level'] == 'twice' and 'definition' in r, r
        r = solve('ilaplace(1/(s^2+1), s, t)')
        assert r['state'] == 'solved' and r['answer'] == '\\sin{\\left(t \\right)}', r
        r = solve('factor(x^4-1)')
        assert r['state'] == 'solved' and r['kind'] == 'factor' and r['plain'].count('(') == 3, r
        r = solve('expand(sin(x+y))')
        assert r['state'] == 'solved' and 'cos' in r['plain'], r
        r = solve('solve(x^2-5*x+6, x)')
        assert r['state'] == 'solved' and r['level'] == 'twice', r
        assert solve('limit(abs(x)/x, x, 0)')['state'] == 'none'
        r = solve("dsolve(y''+y=0, y(x), y(0)=0, y'(0)=1)")
        assert r['state'] == 'solved' and r['kind'] == 'ode' and r['level'] == 'twice' and r['plain'] == 'sin(x)' and r['plot'], r
        r = solve('inverse([[a,1],[1,a]]) for a>1')
        assert r['state'] == 'solved' and r['kind'] == 'matrix' and r['level'] == 'twice', r
        r = solve('plot([tan(x), x], x, -3, 3)')
        assert r['state'] == 'plot' and len(r['plot']['series']) == 2 and len(r['plot']['series'][0]['runs']) == 3, r
        assert solve('int(x^x*sin(exp(x)), x, 0, 1)')['state'] == 'number'
        k = ask('POST', '/api/solve', dict(text='int(x^x*sin(exp(x)), x, 0, 1)'))[1]['id']
        ask('POST', '/api/cancel', dict(id=k))
        assert ask('GET', '/api/job/' + k)[1]['done']
        slow = 'int(x^x*sin(exp(x)), x, 0, 1)'                 # takes the whole time allowed
        ids = [ask('POST', '/api/solve', dict(text=slow))[1]['id'] for _ in range(2 + server.QUEUE)]
        state = [ask('GET', '/api/job/' + k)[1] for k in ids]
        assert [s.get('waiting') for s in state] == [None, None] + list(range(1, server.QUEUE + 1)), state
        assert 'error' in ask('POST', '/api/solve', dict(text=slow))[1], 'the line is full'
        ask('POST', '/api/cancel', dict(id=ids[3]))                 # leaving the line
        assert ask('GET', '/api/job/' + ids[3])[1]['done'] and ask('GET', '/api/job/' + ids[4])[1]['waiting'] == 2
        ask('POST', '/api/cancel', dict(id=ids[0]))                 # a running one stops: the first in line starts
        for _ in range(100):
            if 'waiting' not in ask('GET', '/api/job/' + ids[2])[1]:
                break
            time.sleep(.1)
        assert 'waiting' not in ask('GET', '/api/job/' + ids[2])[1] and ask('GET', '/api/job/' + ids[4])[1]['waiting'] == 1
        for k in ids:
            ask('POST', '/api/cancel', dict(id=k))
        assert ask('GET', '/api/ping', Host='evil.example')[0] == 403
        assert ask('GET', '/data/toc.js', Host='evil.example')[0] == 403
        assert ask('POST', '/api/solve', dict(text='int(x,x,0,1)'), Origin='http://evil.example')[0] == 403
        assert ask('POST', '/api/solve', dict(text='x'), **{'Content-Type': 'text/plain'})[0] == 403
        for path in ['/../README.md', '/%2e%2e/README.md', '/data/', '/pages/', '/../solver/data/library.pkl']:
            assert ask('GET', path)[0] == 404, path
    finally:
        desk.close()
        S.shutdown()
    closing()


def closing():
    """A desk closed while problems run and wait starts nothing more, and leaves no process behind."""
    from gr import server
    d = server.Desk()
    slow = 'int(x^x*sin(exp(x)), x, 0, 1)'
    ids = [d.start(slow)['id'] for _ in range(server.MOST + 1)]
    d.close()
    time.sleep(3)
    assert all(d.jobs[k]['result'] for k in ids), 'the waiting one ends too'
    alive = [h for h in [d.reader, d.spare] + [j['helper'] for j in d.jobs.values() if j['helper']] if h.p.is_alive()]
    assert not alive and sum(j['helper'] is not None for j in d.jobs.values()) == server.MOST, 'nothing started after closing'
    print('a closed desk starts nothing and leaves no process')


if __name__ == '__main__':
    main()
    print('ok')

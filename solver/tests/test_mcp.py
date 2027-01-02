"""The MCP server (mcp_server.py): the protocol over stdin and stdout, solving, bad input, cancelling, and a clean end."""
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]


def main():
    p = subprocess.Popen([sys.executable, str(HERE / 'mcp_server.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    got, junk = queue.Queue(), []

    def read():
        for line in p.stdout:
            try:
                got.put(json.loads(line))
            except ValueError:
                junk.append(line)                           # stdout must carry the messages and nothing else
    threading.Thread(target=read, daemon=True).start()

    def send(m):
        p.stdin.write(json.dumps(m).encode() + b'\n')
        p.stdin.flush()

    def answer(i, seconds=120):
        t = time.time()
        while time.time() - t < seconds:
            try:
                m = got.get(timeout=1)
            except queue.Empty:
                continue
            if m.get('id') == i:
                return m
            raise AssertionError('a reply to another request: %s' % m)
        raise AssertionError('no reply to %s' % i)

    def call(i, problem):
        send(dict(jsonrpc='2.0', id=i, method='tools/call', params=dict(name='solve', arguments=dict(problem=problem))))
        return answer(i)['result']
    try:
        send(dict(jsonrpc='2.0', id=1, method='initialize', params=dict(protocolVersion='2025-06-18', capabilities={}, clientInfo=dict(name='test', version='1'))))
        r = answer(1)['result']
        assert r['protocolVersion'] == '2025-06-18' and r['serverInfo']['name'] == 'maths-workbench' and 'tools' in r['capabilities'], r
        send(dict(jsonrpc='2.0', method='notifications/initialized'))          # no reply
        send(dict(jsonrpc='2.0', id=2, method='ping'))
        assert answer(2)['result'] == {}
        send(dict(jsonrpc='2.0', id=3, method='tools/list'))
        T = answer(3)['result']['tools']
        assert [t['name'] for t in T] == ['solve'] and T[0]['inputSchema']['required'] == ['problem'] and T[0]['annotations']['openWorldHint'] is False, T

        r = call(4, 'int(x^2, x, 0, 1)')
        text = r['content'][0]['text']
        assert not r['isError'] and 'Answer: 1/3' in text and 'checked twice' in text and r['structuredContent']['level'] == 'twice', r
        r = call(5, 'int(1/(x^2+a^2), x, 0, oo)')
        assert 'Answer: pi/(2*a)' in r['content'][0]['text'] and 'Assumed: a > 0' in r['content'][0]['text'], r
        r = call(6, 'int(sin(x)/')
        assert r['isError'] and 'bracket' in r['content'][0]['text'], r
        r = call(7, '   ')
        assert r['isError'], r
        r = call(8, 'plot(sin(x), [x, 0, 6])')
        assert not r['isError'] and 'picture' in r['content'][0]['text'], r
        print('solved, refused and pictures: as they should be')

        send(dict(jsonrpc='2.0', id=9, method='tools/call', params=dict(name='solve', arguments=dict(problem='int(x^x*sin(exp(x)), x, 0, 1)'))))
        time.sleep(2)
        send(dict(jsonrpc='2.0', id=10, method='ping'))                      # answered while a problem is being solved
        assert answer(10, 5)['result'] == {}
        send(dict(jsonrpc='2.0', method='notifications/cancelled', params=dict(requestId=9, reason='test')))
        send(dict(jsonrpc='2.0', id=11, method='ping'))
        assert answer(11, 10)['result'] == {}                               # and no reply to the cancelled one comes first
        time.sleep(3)
        assert got.empty(), 'a cancelled request gets no reply'
        print('a ping is answered during a problem; a cancelled problem stops and gets no reply')

        send(dict(jsonrpc='2.0', id=12, method='resources/list'))
        assert answer(12)['error']['code'] == -32601
        send(dict(jsonrpc='2.0', id=13, method='tools/call', params=dict(name='other', arguments={})))
        assert answer(13)['error']['code'] == -32602
        p.stdin.write(b'not json\n')
        p.stdin.flush()
        assert answer(None)['error']['code'] == -32700
        send(dict(jsonrpc='2.0', id=14, method='initialize', params=dict(protocolVersion='1999-01-01')))
        assert answer(14)['result']['protocolVersion'] == '2025-11-25'
        print('unknown methods, tools, versions and bad JSON: answered as the protocol says')
        assert not junk, junk
    finally:
        p.stdin.close()                                                     # the end of stdin ends the server
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
            raise AssertionError('the server did not end with its input')
    assert p.returncode == 0, p.returncode
    print('the server ends with its input')


if __name__ == '__main__':
    main()
    print('ok')

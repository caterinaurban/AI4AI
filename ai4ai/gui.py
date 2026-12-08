"""
The graphical interface, run locally:

    python3 -m ai4ai.gui [--port 8767] [--no-browser]

starts a small web server on this machine (standard library only) and opens
the interface in the browser; the analysis runs in this Python process.
Stop it with Ctrl+C.
"""

import argparse
import errno
import json
import sys
import threading
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

from . import web

API = {'analyze': web.analyze}


class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, ctype='text/plain; charset=utf-8'):
        data = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            # rebuilt at each request: reloading the page picks up any change
            self._send(200, web.page(), 'text/html; charset=utf-8')
        else:
            self._send(404, 'not found')

    def do_POST(self):
        name = self.path[len('/api/'):] if self.path.startswith('/api/') else None
        if name not in API:
            return self._send(404, 'unknown function')
        try:
            args = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'[]')
            self._send(200, API[name](*args), 'application/json')
        except Exception as e:
            self._send(500, '%s: %s' % (type(e).__name__, e))

    def log_message(self, fmt, *args):  # quiet
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m ai4ai.gui', description='The graphical interface of AI4AI.')
    ap.add_argument('--port', type=int, default=8767)
    ap.add_argument('--no-browser', action='store_true', help='do not open the browser')
    args = ap.parse_args(argv)
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    # only reachable from this machine; if the port is taken (another interface
    # still running), the next free one
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = HTTPServer(('127.0.0.1', port), Handler)
            break
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
    if server is None:
        sys.exit('ports %d to %d are all in use: pass a free one with --port' % (args.port, args.port + 19))
    if server.server_port != args.port:
        print('port %d is in use (another interface still running?): using %d' % (args.port, server.server_port))
    url = 'http://127.0.0.1:%d/' % server.server_port
    print('AI4AI interface at %s (Ctrl+C to stop)' % url)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

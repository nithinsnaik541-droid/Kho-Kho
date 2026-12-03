"""
Local Development Server for the Kho-Kho GA Vercel Web App
---------------------------------------------------------
Serves static files from public/ and dispatches /api/optimize to the exact
Vercel Python serverless handler in api/optimize.py.
"""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(ROOT_DIR, "public")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from api.optimize import handler as OptimizeHandler


class LocalVercelHandler(SimpleHTTPRequestHandler):
    """Combined static + /api/optimize handler matching Vercel routing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=PUBLIC_DIR, **kwargs)

    def _delegate_to_api(self, method_name: str) -> None:
        # Temporarily bind OptimizeHandler methods onto this request instance
        api_method = getattr(OptimizeHandler, method_name)
        api_method(self)

    def do_OPTIONS(self) -> None:
        if self.path.startswith("/api/optimize"):
            self._delegate_to_api("do_OPTIONS")
        else:
            self.send_response(204)
            self.end_headers()

    def do_GET(self) -> None:
        if self.path.startswith("/api/optimize"):
            self._delegate_to_api("do_GET")
        else:
            if self.path == "/":
                self.path = "/index.html"
            super().do_GET()

    def do_POST(self) -> None:
        if self.path.startswith("/api/optimize"):
            self._delegate_to_api("do_POST")
        else:
            self.send_error(404, "Endpoint not found")


# Reuse _send_json helper on LocalVercelHandler
LocalVercelHandler._send_json = OptimizeHandler._send_json


def run_server(host: str = "127.0.0.1", port: int = 3000) -> None:
    server = ThreadingHTTPServer((host, port), LocalVercelHandler)
    print(f"Kho-Kho GA Vercel App running locally at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "3000"))
    run_server(port=port)

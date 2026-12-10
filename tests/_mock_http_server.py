"""Subprocess-based mock HTTP server for testing Rust HTTP clients.

This module is designed to be run as a subprocess to provide true process
isolation when testing Rust HTTP clients (like reqwest) from Python tests.

Usage:
    python -m tests._mock_http_server <port> <json_response>
    python -m tests._mock_http_server <port> <json_routes_dict>

The server:
- Listens on 127.0.0.1:<port>
- Prints "READY:<port>" to stdout when ready
- For simple mode: handles one POST request, prints "BODY:<json>" to stdout
- For routes mode: handles multiple requests based on path matching
- Responds with the provided JSON response
- Routes mode accepts ``__status_sequence__``: {route: [status, ...]} returned in order
  for that route's requests, then 200; ``__body_sequence__``: {route: [body, ...]}
  likewise, then the route's own body; and ``__delay_sequence__``: {route: [seconds, ...]}
  waited in order before each of that route's requests is logged and answered, then none
"""
import json
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer


def bind_without_name_lookup(server: HTTPServer) -> None:
    """HTTPServer.server_bind without its socket.getfqdn(host) call.

    That call is a reverse DNS lookup of the loopback address, which takes about 30 s on
    GitHub's macOS runners, once per server started. Nothing in the tests reads the name.
    """
    socketserver.TCPServer.server_bind(server)
    server.server_name, server.server_port = server.server_address[:2]


class CaptureHandler(BaseHTTPRequestHandler):
    """HTTP handler that captures request body and returns configured response."""

    def _handle_request(self, method: str):
        try:
            self._handle_request_inner(method)
        except Exception:
            # If anything throws inside the handler the response never
            # reaches the client and reqwest reports a confusing
            # "connection closed before message completed" instead of the
            # actual root cause. Surface the full traceback to stderr so
            # the test driver can capture it.
            import sys as _sys
            import traceback as _traceback

            print(
                f"MOCK HANDLER EXCEPTION ({method} {self.path}):",
                file=_sys.stderr,
                flush=True,
            )
            _traceback.print_exc(file=_sys.stderr)
            _sys.stderr.flush()
            raise

    def _handle_request_inner(self, method: str):
        """Common handler for all HTTP methods."""
        # Read request body if present
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else b""

        path = self.path
        routes = getattr(self.server, "routes", None)

        if routes:
            # Routes mode: prefer method-keyed routes ("POST /tags/"), then
            # fall back to path-only routes ("/tags/"). Insertion order wins
            # within each group.
            response_data = None
            matched_key = None
            for route_key, route_response in routes.items():
                if " " in route_key:
                    route_method, route_path = route_key.split(" ", 1)
                    if method == route_method and path.startswith(route_path):
                        response_data, matched_key = route_response, route_key
                        break
            if response_data is None:
                for route_key, route_response in routes.items():
                    if " " in route_key:
                        continue
                    if path.startswith(route_key):
                        response_data, matched_key = route_response, route_key
                        break
            delay = self.server.next_delay(matched_key)
            if delay:
                time.sleep(delay)
            status = self.server.next_status(matched_key)
            response_data = self.server.next_body(matched_key, response_data)

            if response_data is None:
                # Default response for unmatched routes
                response_data = '""'

            # Print request info for debugging / structured capture.
            #
            # PUT bodies are binary (zarr-encoded frame shards) and can
            # contain any byte 0x00–0xFF, so they can't be safely round-
            # tripped through Python's text-mode stdout: on Windows CI
            # the default stdout encoding is cp1252, which fails to encode
            # byte values like 0x93. We log a length placeholder for PUTs
            # and keep the actual body only for POSTs (which carry JSON).
            if method == "PUT":
                body_str = f"<{len(body)} bytes>"
            else:
                # POST bodies are JSON / ASCII — decode normally and
                # silently replace any stray non-text bytes so a
                # malformed body still won't crash the handler.
                body_str = (
                    body.decode("utf-8", errors="replace") if body else ""
                )
            print(f"REQUEST:{method}:{path}:{body_str}", flush=True)
        else:
            # Simple mode: single response for all requests
            response_data = self.server.response_data
            status = 200
            print(f"BODY:{body.decode()}", flush=True)

        # Send response.
        # `Connection: close` tells reqwest's pool not to reuse this socket
        # for the next request. Default Python BaseHTTPRequestHandler is
        # HTTP/1.0, so each connection only handles one request anyway —
        # but reqwest doesn't know that and will try to pipeline. Without
        # this header the next pooled request sees a half-closed socket
        # and fails ("PUT bytes failed" / "connection closed before message
        # completed"), most reproducibly on Windows.
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(response_data))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(response_data.encode())

    def do_GET(self):
        self._handle_request("GET")

    def do_POST(self):
        self._handle_request("POST")

    def do_PUT(self):
        self._handle_request("PUT")

    def log_message(self, format, *args):
        """Suppress default logging."""


class MultiRequestServer(ThreadingHTTPServer):
    """Threaded HTTP server that handles concurrent connections.

    Tokio uploads from multiple streams arrive in tight bursts; serving
    them serially (or with a small listen backlog) caused silent connection
    drops under load. Using ThreadingHTTPServer + a generous backlog lets
    the mock keep up.
    """

    request_queue_size = 256

    def __init__(
        self,
        *args,
        max_requests: int = 1,
        status_sequences=None,
        body_sequences=None,
        delay_sequences=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.max_requests = max_requests
        # route key -> status codes returned in order; 200 once exhausted.
        self.status_sequences = {k: list(v) for k, v in (status_sequences or {}).items()}
        # route key -> response bodies returned in order; the route's own once exhausted.
        self.body_sequences = {k: list(v) for k, v in (body_sequences or {}).items()}
        # route key -> seconds to wait before answering, in order; no wait once exhausted.
        self.delay_sequences = {k: list(v) for k, v in (delay_sequences or {}).items()}
        self._count_lock = threading.Lock()
        self.request_count = 0
        self._done = threading.Event()

    def handle_requests(self):
        """Serve until max_requests have been handled (or forever if the
        server is told to shut down).
        """
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        self._done.wait()
        self.shutdown()
        thread.join(timeout=2)

    def next_status(self, route_key) -> int:
        with self._count_lock:
            queue = self.status_sequences.get(route_key)
            return queue.pop(0) if queue else 200

    def next_body(self, route_key, default: str) -> str:
        with self._count_lock:
            queue = self.body_sequences.get(route_key)
            return queue.pop(0) if queue else default

    def next_delay(self, route_key) -> float:
        with self._count_lock:
            queue = self.delay_sequences.get(route_key)
            return queue.pop(0) if queue else 0.0

    def process_request_thread(self, request, client_address):
        """Override to count handled requests and signal completion."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._count_lock:
                self.request_count += 1
                if self.request_count >= self.max_requests:
                    self._done.set()


def run_server(port: int, response_data: str) -> None:
    """Run the mock HTTP server."""
    # Try to parse as routes dict
    try:
        routes = json.loads(response_data)
        if isinstance(routes, dict) and routes.get("__routes__"):
            # Routes mode
            del routes["__routes__"]
            max_requests = routes.pop("__max_requests__", 10)
            status_sequences = routes.pop("__status_sequence__", None)
            body_sequences = routes.pop("__body_sequence__", None)
            delay_sequences = routes.pop("__delay_sequence__", None)
            server = MultiRequestServer(
                ("127.0.0.1", port),
                CaptureHandler,
                max_requests=max_requests,
                status_sequences=status_sequences,
                body_sequences=body_sequences,
                delay_sequences=delay_sequences,
            )
            server.routes = routes
            print(f"READY:{port}", flush=True)
            server.handle_requests()
            return
    except (json.JSONDecodeError, TypeError):
        pass

    # Simple mode: single request with static response
    server = HTTPServer(("127.0.0.1", port), CaptureHandler)
    server.response_data = response_data
    print(f"READY:{port}", flush=True)
    server.handle_request()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <port> <json_response>", file=sys.stderr)
        sys.exit(1)

    port = int(sys.argv[1])
    response_data = sys.argv[2]
    HTTPServer.server_bind = bind_without_name_lookup
    run_server(port, response_data)

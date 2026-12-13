"""Lightweight static launcher for the SEFH/ISEF Judge Defense Simulator.

Runs purely with Python's built-in http.server on http://127.0.0.1:8767
without modifying any repository datasets, scripts, or outputs.

Run from the repository root:
    python judge_simulator/server.py
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent


class SimulatorHandler(SimpleHTTPRequestHandler):
    """Serve static HTML, CSS, and ES6 JS modules with explicit MIME types."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SIM_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the SEFH/ISEF Judge Defense Simulator.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8767, help="Port to listen on (default: 8767)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), SimulatorHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"SEFH/ISEF Judge Defense Simulator running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Judge Defense Simulator server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

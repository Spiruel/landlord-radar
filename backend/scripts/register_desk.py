#!/usr/bin/env python3
"""The Register desk: refresh council registers by hand from one page.

    uv run python scripts/register_desk.py          # then open http://127.0.0.1:8790

With the register collector extension installed (see the desk page), searching a
council's register in Chrome sends each results page here; a council is loaded as
soon as every district is covered, and the next council opens. Registers from
anywhere else (PDF, spreadsheet, emailed CSV) can be dropped onto the page.
Rebuild and Publish are buttons.

Listens on 127.0.0.1 only. Requests from web pages other than this one and the
collector extension are refused, so a site you visit can't post to it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from landlord_radar.register_desk import Desk

BACKEND = pathlib.Path(__file__).resolve().parent.parent
PAGE = BACKEND / "desk" / "index.html"
MAX_BODY = 200 * 1024 * 1024


def make_handler(desk: Desk, port: int):
    own = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "RegisterDesk/1"

        def log_message(self, fmt, *args):  # quieter console
            if not self.path.startswith("/api/councils") and not self.path.startswith("/api/jobs"):
                super().log_message(fmt, *args)

        # -- safety: only this page and the extension may call the API
        def _allowed(self, *, page_only: bool = False) -> bool:
            if self.headers.get("Host") not in hosts:  # DNS rebinding
                return False
            origin = self.headers.get("Origin")
            if origin is None:
                return not page_only or self.command == "GET"
            if origin in own:
                return True
            return not page_only and origin.startswith("chrome-extension://")

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("too large")
            return self.rfile.read(n) if n else b""

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                if self.headers.get("Host") not in hosts:
                    return self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
                body = PAGE.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if not self._allowed():
                return self._json({"ok": False, "error": "forbidden"}, HTTPStatus.FORBIDDEN)
            if url.path == "/api/councils":
                return self._json({"ok": True, "councils": desk.councils()})
            if url.path == "/api/next":
                return self._json({"ok": True, "next": desk.next_register((q.get("after") or [""])[0])})
            if url.path == "/api/jobs":
                return self._json({"ok": True, "jobs": desk.job_views()})
            if url.path == "/api/capture":
                cap = desk.read_capture((q.get("host") or [""])[0])
                return self._json({"ok": cap is not None, "capture": cap})
            return self._json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            url = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            page_only = url.path in ("/api/rebuild", "/api/publish", "/api/upload", "/api/load")
            if not self._allowed(page_only=page_only):
                return self._json({"ok": False, "error": "forbidden"}, HTTPStatus.FORBIDDEN)
            try:
                body = self._body()
            except ValueError:
                return self._json({"ok": False, "error": "too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            if url.path == "/api/capture":
                try:
                    cap = json.loads(body or b"null")
                except ValueError:
                    return self._json({"ok": False, "error": "not JSON"}, HTTPStatus.BAD_REQUEST)
                return self._json(desk.save_capture(cap))
            if url.path == "/api/upload":
                return self._json(desk.save_upload(q.get("council", ""), q.get("filename", ""), body, q.get("snapshot") or None))
            if url.path == "/api/load":
                job = desk.ingest(q.get("council", ""))
                return self._json({"ok": bool(job), "job": job.id if job else None})
            if url.path == "/api/rebuild":
                job = desk.rebuild()
                return self._json({"ok": True, "job": job.id if job else None})
            if url.path == "/api/publish":
                job = desk.publish()
                return self._json({"ok": True, "job": job.id if job else None})
            return self._json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8790, help="The extension expects 8790")
    args = ap.parse_args()
    desk = Desk(BACKEND)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(desk, args.port))
    print(f"Register desk on http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

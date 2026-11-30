"""
server.py - the live page. Python standard library only; serves ONE html page and two small json routes.

  python3 server.py --search-dir scratch_demo [--port 0]        (port 0 = pick a free port and print it)

Routes:
  GET  /            the page (web/index.html; no external scripts, fonts or images: the venue network may be bad)
  GET  /api/state   everything the page draws: events, budget, runs (leaderboard rows), forecast, exam result
  GET  /api/png?path=analyses/<name>/<file>.png | runs/run_NNN/plots/<file>.png   only these pictures, path-checked
  GET  /api/cpic?name=<card picture>.svg|png   the Communicator's pictures only (S/communicator/)
  GET  /api/file?name=<script>.py&v=<n|latest>   a script the Researcher wrote (text + diff against the previous version), work/_versions/ only
  POST /api/start  the Start button: runs the fixed script given with --start-script (only then); no input of the request is used
  POST /api/present   the Present results button: the running search ends after its current run, then forecast, exam, presentation
  POST /api/reset     the Restart button: stops a running search and goes back to the start screen
  POST /api/say      one sentence -> sound, forwarded to voice.py on 127.0.0.1:8813 (this server holds no key)
  POST /api/hint    {"text": "..."} -> becomes a `hint` event (role human) the Supervisor reads at its next decision

Safety:
  - binds to 127.0.0.1 only (check_local_bind refuses anything else), and answers only requests whose Host header is local
    (blocks DNS-rebinding tricks from other websites)
  - holds NO key: the server never reads ANTHROPIC_API_KEY; only orchestrator.py may.
  - hint text: at most 500 characters, at most 1 hint per second.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import state_view
from frame import events

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
MAX_HINT_CHARS = 500


def check_local_bind(host):
    """Refuse every address except loopback."""
    if host not in LOCAL_HOSTS:
        raise ValueError(f"refusing to bind to {host!r}: the server listens on 127.0.0.1 only")
    return "127.0.0.1"


class Stage:
    """Which search folder the page shows, and the run started with the Start button (one at a time)."""

    def __init__(self, search_dir, start_script=None):
        self.voice_url, self.voice_usd = "http://127.0.0.1:8813/", 0.0
        self.idle_dir = search_dir                         # the start screen
        self.search_dir, self.start_script, self.process, self.lock = search_dir, start_script, None, threading.Lock()

    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        """Start the FIXED demo script with a fresh folder. Nothing from the request is used. Returns an error text or None."""
        with self.lock:
            if not self.start_script:
                return "this page was started without a start button"
            if self.running():
                return "a run is already going"
            folder = os.path.join(HERE, "scratch_demo_" + time.strftime("%m%d_%H%M%S"))
            os.makedirs(folder)
            self.process = subprocess.Popen(["bash", self.start_script, folder], cwd=HERE, stdin=subprocess.DEVNULL, start_new_session=True,
                                            stdout=open(os.path.join(folder, "run.out"), "w"), stderr=subprocess.STDOUT)
            self.search_dir, self.voice_usd = folder, 0.0
            return None


    def reset(self):
        """Back to the start screen, at any time. A run started with the Start button is stopped (its folder stays on disk)."""
        with self.lock:
            if self.running():                             # the whole process group: loop, Communicator, training
                for sign, patience in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 2.0)):
                    try:
                        os.killpg(self.process.pid, sign)
                        self.process.wait(timeout=patience)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                    except ProcessLookupError:
                        break
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)      # whatever of the group is still there
                except (ProcessLookupError, PermissionError):
                    pass
                # a training script runs in its own session (runner.py); it is found by its run folder
                subprocess.run(["pkill", "-KILL", "-f", "[-]-run-dir " + re.escape(self.search_dir) + "/runs/"], check=False)
            self.search_dir, self.voice_usd = self.idle_dir, 0.0
            return None

    def present(self):
        """End the running search after its current run: forecast, exam, presentation. Returns an error text or None."""
        if not self.running():
            return "no run is going"
        open(os.path.join(self.search_dir, "present.request"), "w").close()
        return None


def make_handler(stage):
    if isinstance(stage, str):
        stage = Stage(stage)
    last_hint = {"t": 0.0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                 # keep the terminal quiet
            pass

        def _host_ok(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in LOCAL_HOSTS

        def _send(self, code, body, content_type="application/json"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _say(self):
            """Forward one sentence to voice.py (its own process, the only one with the OpenAI key) and return the sound; 502 = use the Mac's voice."""
            try:
                wish = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 4000)))
                text, role = str(wish["text"])[:700], str(wish.get("role", ""))
                request = urllib.request.Request(stage.voice_url, json.dumps({"text": text, "role": role}).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=20) as response:
                    data, stored, kind = response.read(), response.headers.get("X-Stored") == "1", response.headers.get("Content-Type", "audio/mpeg")
            except (OSError, ValueError, KeyError, TypeError):
                return self._send(502, '{"error": "no voice"}')
            if not stored:
                stage.voice_usd += len(text) / 15 / 60 * 0.015          # estimate: 15 characters per second, 1.5 cents per minute
            self.send_response(200)
            self.send_header("Content-Type", "audio/mp4" if kind == "audio/mp4" else "audio/mpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, '{"error": "bad host"}')
            if self.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(HERE, "web", "index.html"), "rb").read(), "text/html")
            if self.path.startswith("/api/state"):
                return self._send(200, json.dumps({**state_view.read_state(stage.search_dir), "can_start": bool(stage.start_script) and not stage.running(), "voice_usd": round(stage.voice_usd, 3), "running": stage.running(), "present_requested": os.path.exists(os.path.join(stage.search_dir, "present.request")), "folder": os.path.basename(stage.search_dir)}, default=str))
            url = urlparse(self.path)
            if url.path == "/api/png":                   # ONLY analyses/<name>/*.png and runs/run_NNN/plots/*.png of this search folder
                path = state_view.safe_png_path(stage.search_dir, (parse_qs(url.query).get("path") or [""])[0])
                if path is None:
                    return self._send(404, '{"error": "not found"}')
                data = open(path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(data)
            if url.path == "/api/cpic":                  # ONLY the Communicator's own pictures (S/communicator/<name>.svg|png)
                path = state_view.safe_card_picture_path(stage.search_dir, (parse_qs(url.query).get("name") or [""])[0])
                if path is None:
                    return self._send(404, '{"error": "not found"}')
                data = open(path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml" if path.endswith(".svg") else "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(data)
            if url.path == "/api/file":                  # ONLY scripts the Researcher wrote (work/_versions/), as text + diff
                query = parse_qs(url.query)
                try:
                    found = state_view.read_file_version(stage.search_dir, (query.get("name") or [""])[0], (query.get("v") or ["latest"])[0])
                except ValueError:
                    found = None
                if found is None:
                    return self._send(404, '{"error": "not found"}')
                return self._send(200, json.dumps(found))
            self._send(404, '{"error": "not found"}')

        def do_POST(self):
            if self._host_ok() and self.path in ("/api/start", "/api/present", "/api/reset", "/api/say"):
                origin = self.headers.get("Origin")        # only our own page may press Start (it costs money): no other website, no plain form
                own = origin is None or urlparse(origin).netloc == self.headers.get("Host")
                if not own or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self._send(403, '{"error": "refused"}')
                if self.path == "/api/say":
                    return self._say()
                problem = {"/api/start": stage.start, "/api/present": stage.present, "/api/reset": stage.reset}[self.path]()
                return self._send(409 if problem else 200, json.dumps({"ok": problem is None, "error": problem}))
            if not self._host_ok() or self.path != "/api/hint":
                return self._send(403 if not self._host_ok() else 404, '{"error": "refused"}')
            try:
                length = int(self.headers.get("Content-Length", "0"))
                text = str(json.loads(self.rfile.read(min(length, 4000)))["text"]).strip()
            except (ValueError, KeyError, TypeError):
                return self._send(400, '{"error": "send json like {\\"text\\": \\"smaller model\\"}"}')
            if not text or len(text) > MAX_HINT_CHARS:
                return self._send(400, '{"error": "hint must be 1-500 characters"}')
            if time.time() - last_hint["t"] < 1.0:
                return self._send(429, '{"error": "one hint per second"}')
            last_hint["t"] = time.time()
            events.log_event(os.path.join(stage.search_dir, "events.jsonl"), "human", "hint", {"text": text})
            self._send(200, '{"ok": true}')

    return Handler


def serve(search_dir, host="127.0.0.1", port=0, start_script=None):
    host = check_local_bind(host)
    httpd = ThreadingHTTPServer((host, port), make_handler(Stage(os.path.abspath(search_dir), start_script)))
    return httpd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--start-script", default=None, help="script behind the Start button; it is called with one argument, the new search folder")
    args = parser.parse_args()
    server = serve(args.search_dir, args.host, args.port, args.start_script)
    print(f"PAGE http://127.0.0.1:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

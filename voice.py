"""
voice.py - the spoken narration: OpenAI text-to-speech, or (without a working key) the best voices installed on this Mac. A SEPARATE small process: it is the only one that holds the OpenAI key.

  ./local_voice_key.sh .venv/bin/python voice.py        (demo_live.sh does this; the key is in OPENAI_API_KEY for this process only)

 - listens on 127.0.0.1 only; server.py forwards POST /api/say to it. POST {"text": "...", "role": "moderator"} -> mp3
 - only the spoken text goes to OpenAI: no pictures, no data.
 - every sentence is kept in scratch_voice/ so it is paid only once; --prewarm FILE speaks the slides of an intro.json in advance.
 - at most MAX_CHARS characters per start (about one dollar); after that, or on any error, the page uses the Mac's own voices.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "scratch_voice")
MODEL, MAX_CHARS = "gpt-4o-mini-tts", 60_000
VOICES = {"moderator": ("marin", "Warm, clear host of a live science show. Lively but calm, natural pace."),
          "supervisor": ("cedar", "Experienced research lead. Low, calm and slow, precise, a little strict."),
          "researcher": ("fable", "Curious young scientist thinking aloud. Quick, bright and energetic, a little higher in pitch."),
          "runner": ("marin", "Short, neutral announcement."),
          "examiner": ("ash", "Formal examiner. Slow, clear, neutral.")}
used, lock = {"chars": 0, "openai": True}, threading.Lock()
# natural Mac voices per role, first installed one is taken (more: System Settings > Accessibility > Spoken Content > System voice > Manage voices)
# NOTE 2026-11-30: the three who talk (moderator = the Communicator, supervisor, researcher) must never share a voice. Before, every list
# ended in "Ava (Premium)", the only natural voice installed there, so all three sounded the same whenever the Mac spoke.
# Now each list ends in a DIFFERENT standard voice (Daniel: British man, Karen: Australian woman, Moira: Irish woman).
MAC_VOICES = {"moderator": ["Ava (Premium)", "Zoe (Premium)", "Ava", "Samantha"],
              "supervisor": ["Jamie (Premium)", "Evan (Enhanced)", "Nathan (Enhanced)", "Tom (Enhanced)", "Daniel"],
              "researcher": ["Zoe (Premium)", "Serena (Premium)", "Joelle (Enhanced)", "Karen", "Samantha"],
              "examiner": ["Serena (Premium)", "Moira", "Daniel"]}
MAC_RATE = {"moderator": 180, "supervisor": 170, "researcher": 192, "examiner": 168}


def installed_voices():
    lines = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout.splitlines()
    return {re.split(r"\s{2,}|\s+[a-z]{2}_[A-Z]{2}", line)[0].strip() for line in lines}


INSTALLED = installed_voices() if sys.platform == "darwin" else set()


def mac_speech(text, role):
    """Sound (m4a) spoken by a natural voice of this Mac: free, nothing leaves the computer. Raises when no natural voice is installed."""
    taken = {next((v for v in MAC_VOICES[other] if v in INSTALLED), None) for other in ("moderator", "supervisor", "researcher") if other != role} if role in ("supervisor", "researcher") else set()
    wanted = [v for v in MAC_VOICES.get(role, MAC_VOICES["moderator"]) if v in INSTALLED]
    voice = next((v for v in wanted if v not in taken or role == "moderator"), wanted[0] if wanted else None)   # never the voice another talker already has
    if voice is None:
        raise RuntimeError("no natural Mac voice installed")
    rate = MAC_RATE.get(role, 180)
    path = os.path.join(CACHE, hashlib.sha256(f"mac|{voice}|{rate}|{text}".encode()).hexdigest()[:32] + ".m4a")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        raw = path + f".{threading.get_ident()}.aiff"
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", raw, "-f", "-"], input=text.replace("[[", "").encode(), check=True, timeout=25)
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", raw, raw + ".m4a"], check=True, timeout=25, capture_output=True)
        os.replace(raw + ".m4a", path)
        os.remove(raw)
    return open(path, "rb").read()


def spoken(text):
    """The text as it should be read aloud."""
    for pattern, new in ((r"run_0*(\d+)", r"run \1"), (r"\b[\w-]+\.py\b", "the script"), (r"\s?%", " percent"), (r"(\d+) x (\d+)", r"\1 by \2"),
                         (r"\(?CC BY 4\.0\)?", ""), (r"H&E", "H and E"), (r"_", " ")):
        text = re.sub(pattern, new, text)
    return text


def speech(text, role):
    """Returns (mp3 bytes, was it already stored)."""
    text = spoken(text)
    voice, how = VOICES.get(role, VOICES["moderator"])
    path = os.path.join(CACHE, hashlib.sha256(f"{MODEL}|{voice}|{how}|{text}".encode()).hexdigest()[:32] + ".mp3")
    if os.path.exists(path):
        return open(path, "rb").read(), True
    if not used["openai"] or not os.environ.get("OPENAI_API_KEY", "").startswith("sk-"):
        return mac_speech(text, role), True
    with lock:
        if used["chars"] + len(text) > MAX_CHARS:
            return mac_speech(text, role), True
        used["chars"] += len(text)
    body = json.dumps({"model": MODEL, "voice": voice, "input": text, "instructions": how, "response_format": "mp3"}).encode()
    request = urllib.request.Request("https://api.openai.com/v1/audio/speech", body, {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            data = response.read()
    except OSError as error:                               # refused key, no network, too slow: the Mac speaks
        if getattr(error, "code", 0) in (401, 403):
            used["openai"] = False
        print("OpenAI did not answer:", getattr(error, "code", type(error).__name__), flush=True)
        return mac_speech(text, role), True
    os.makedirs(CACHE, exist_ok=True)
    with open(path + f".{threading.get_ident()}.tmp", "wb") as handle:
        handle.write(data)
    os.replace(handle.name, path)
    return data, False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] != "127.0.0.1" or self.headers.get("Origin"):     # only server.py, never a web page
                raise PermissionError("refused")
            wish = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 4000)))
            text = str(wish["text"]).strip()
            if not 0 < len(text) <= 700:
                raise ValueError("text must be 1-700 characters")
            data, stored = speech(text, str(wish.get("role", "")))
            self.send_response(200)
            self.send_header("Content-Type", "audio/mp4" if data[4:8] == b"ftyp" else "audio/mpeg")
            self.send_header("X-Stored", "1" if stored else "0")
        except Exception as error:
            detail = f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
            print("no speech:", detail, flush=True)
            data = json.dumps({"error": detail}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8813)
    parser.add_argument("--prewarm", default=None)
    parser.add_argument("--test", default=None, help="speak one sentence into the cache and end")
    args = parser.parse_args()
    if args.test:
        for role in ("moderator", "supervisor", "researcher"):
            t = time.time()
            try:
                data, stored = speech(args.test, role)
                print(role, VOICES[role][0], len(data), "bytes", round(time.time() - t, 1), "s")
            except urllib.error.HTTPError as error:
                print(role, "HTTP", error.code, json.loads(error.read() or b"{}").get("error", {}).get("message", "")[:200])
    else:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        if args.prewarm and os.path.exists(args.prewarm):
            def prewarm():
                for s in json.load(open(args.prewarm))["slides"]:
                    try:
                        speech(s["title"] + ". " + s["text"], "moderator")
                    except Exception as error:
                        print("prewarm:", type(error).__name__, flush=True)
            threading.Thread(target=prewarm, daemon=True).start()
        server.serve_forever()

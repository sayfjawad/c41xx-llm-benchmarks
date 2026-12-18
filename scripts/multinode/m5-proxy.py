#!/usr/bin/env python3
"""Proxy between the 43-point battery and llama-server for Mistral 5 (NemoChonk).
The chat template has no thinking-off switch (only reasoning_effort low/high/max), so:
  enable_thinking False or absent -> low ; enable_thinking True -> high ; max_tokens raised to >= MIN_TOK.
Usage: m5-proxy.py <listen-port> <backend-port>"""
import json, os, sys, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
LISTEN, BACK = int(sys.argv[1]), int(sys.argv[2]); MIN_TOK = int(os.environ.get("MIN_TOK", 8000)); BUDGET = int(os.environ.get("THINK_BUDGET", 0))

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def fwd(self, data=None):
        req = urllib.request.Request(f"http://127.0.0.1:{BACK}{self.path}", data=data, headers={"Content-Type": "application/json"})
        try: r = urllib.request.urlopen(req, timeout=7200); code = r.status
        except urllib.error.HTTPError as e: r = e; code = e.code
        out = r.read(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def do_GET(self): self.fwd()
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if BUDGET and self.path.endswith("/chat/completions"):   # THINK_BUDGET=N: effort low, thinking cut at N tokens (1Cat only; ignored with enable_thinking=false)
            (b.get("chat_template_kwargs") or {}).pop("enable_thinking", None)
            b["reasoning_effort"] = "low"; b["thinking_token_budget"] = BUDGET
        elif not os.environ.get("KEEP_THINKING"):   # KEEP_THINKING=1: only raise max_tokens (1Cat accepts enable_thinking)
            kw = b.setdefault("chat_template_kwargs", {})
            kw["reasoning_effort"] = "high" if kw.pop("enable_thinking", False) else "low"
        if MIN_TOK: b["max_tokens"] = max(b.get("max_tokens", 0), MIN_TOK)
        self.fwd(json.dumps(b).encode())
ThreadingHTTPServer(("127.0.0.1", LISTEN), H).serve_forever()

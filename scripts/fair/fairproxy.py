#!/usr/bin/env python3
"""OpenAI endpoint that forces one thinking mode on every request of the existing tests. Usage: fairproxy.py PORT nano|qwen MODE"""
import json, os, sys, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fairgen import CFG, gen
PORT, FAM, MODE = int(sys.argv[1]), sys.argv[2], sys.argv[3]; ROOM = int(os.environ.get("ROOM", 16000)); C = CFG[FAM]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, code, b): self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def raw(self, data=None):
        try: r = urllib.request.urlopen(urllib.request.Request(C["url"] + self.path, data, {"Content-Type": "application/json"}), timeout=3600); self.out(r.status, r.read())
        except urllib.error.HTTPError as e: self.out(e.code, e.read())
    def do_GET(self): self.raw()
    def do_POST(self):
        d = self.rfile.read(int(self.headers["Content-Length"])); b = json.loads(d)
        if not self.path.endswith("/chat/completions"): return self.raw(d)
        for k in ("chat_template_kwargs", "reasoning_effort", "stream", "stream_options"): b.pop(k, None)
        b["max_tokens"] = ROOM
        if b.get("tools") or any(m["role"] == "tool" or m.get("tool_calls") for m in b["messages"]):
            if FAM == "nano": b.update({"reasoning_effort": "low", "thinking_token_budget": 1 if MODE == "off" else int(MODE[3:])} if MODE == "off" or MODE.startswith("cap") else {"reasoning_effort": MODE})
            elif FAM == "qwen4" and MODE != "off": b.update({"reasoning_effort": "low", "thinking_token_budget": int(MODE[3:])} if MODE.startswith("cap") else {"reasoning_effort": MODE})
            else: b["chat_template_kwargs"] = {"enable_thinking": MODE != "off"}
            return self.raw(json.dumps(b).encode())
        try:
            x = {k: b[k] for k in ("top_p", "top_k", "seed") if k in b}
            try: o = gen(FAM, MODE, b["messages"], ROOM, b.get("temperature", 0), x)
            except urllib.error.HTTPError as e:   # prompt + ROOM does not fit the window: try again with 4000
                if e.code != 400: raise
                o = gen(FAM, MODE, b["messages"], 4000, b.get("temperature", 0), x)
            self.out(200, json.dumps({"id": "fair", "object": "chat.completion", "model": C["model"], "choices": [{"index": 0, "finish_reason": o["finish"], "message": {"role": "assistant", "content": o["content"], "reasoning_content": o["reasoning"]}}],
                "usage": {"prompt_tokens": o["prompt_tokens"], "completion_tokens": o["completion_tokens"], "total_tokens": o["prompt_tokens"] + o["completion_tokens"]}}).encode())
        except Exception as e: self.out(500, json.dumps({"error": str(e)[:300]}).encode())
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

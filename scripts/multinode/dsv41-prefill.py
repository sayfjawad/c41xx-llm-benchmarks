#!/usr/bin/env python3
"""Prefill/decode measurement against a llama-server (DeepSeek-V4.1 GGUF test, 2026-12-17).
Usage: dsv41-prefill.py [url] [sizes...]   e.g. dsv41-prefill.py http://127.0.0.1:8092 4000 16000
Uses llama-server's own `timings` (prompt_per_second / predicted_per_second), thinking off, temperature 0."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8092"
SIZES = [int(s) for s in sys.argv[2:]] or [4000, 16000]
WORDS = ("De gemeente publiceerde een rapport over de bereikbaarheid van het centrum, het parkeerbeleid, "
         "de fietsroutes en de plannen voor nieuwe woningen aan de rand van de stad.").split()

for target in SIZES:
    n = int(target / 1.35)
    txt = " ".join(WORDS[i % len(WORDS)] + (f" ({i})" if i % 50 == 0 else "") for i in range(n))
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": txt + "\n\nVat dit samen in één zin."}],
            "max_tokens": 64, "temperature": 0, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    t = r.get("timings", {})
    print(f"prompt {r['usage']['prompt_tokens']} tok: prefill {t.get('prompt_per_second', 0):.1f} t/s "
          f"({t.get('prompt_ms', 0) / 1000:.0f} s), decode {t.get('predicted_per_second', 0):.1f} t/s, "
          f"wall {time.time() - t0:.0f} s", flush=True)

#!/usr/bin/env python3
"""Reliability of the council-minutes task under different thinking controls, each N times, 5 at a time, T=0.7, max_tokens 3000
(the cap of the original battery) unless stated. ok = all 3 headers present. Usage: m5-reliability.py URL MODEL OUT.json"""
import json, os, re, sys, time, statistics as st, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL, MODEL, OUT = sys.argv[1:4]; N = 10
src = open(os.path.join(os.environ.get("BENCH_DIR", "/data/bench-run/c41xx/scripts"), "bench_hard.py")).read()
ns = {"__name__": "x"}; i = src.index("PROMPTS"); end = src.index("\n}\n", i) + 3
exec("import os,sys,json,re\n" + "\n".join(re.findall(r'(?ms)^TRANSCRIPT\w*\s*=.*?(?:""".*?"""|\n\))', src)) + "\n" + src[i:end], ns)
PROMPT = ns["PROMPTS"]["scribr_notulen"]; HEAD = ["## Besluiten", "## Actiepunten", "## Openstaande vragen"]
V = {"thinking_off": {"chat_template_kwargs": {"enable_thinking": False}}, "low": {"reasoning_effort": "low"}, "high": {"reasoning_effort": "high"},
     "off_room8000": {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 8000},
     "low_budget500": {"reasoning_effort": "low", "thinking_token_budget": 500}, "low_budget1000": {"reasoning_effort": "low", "thinking_token_budget": 1000},
     "high_budget1000": {"reasoning_effort": "high", "thinking_token_budget": 1000}}
def one(x):
    b = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 3000, "temperature": 0.7, **x}
    t = time.time()
    try: r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    except Exception as e: return {"ok": False, "error": str(e)[:200], "s": 0, "tok": 0, "finish": "error", "content": ""}
    c = r["choices"][0]; txt = c["message"].get("content") or ""
    return {"ok": all(h in txt for h in HEAD), "s": round(time.time() - t, 1), "tok": r["usage"]["completion_tokens"], "finish": c.get("finish_reason"), "content": txt}
res = {}
for k, x in V.items():
    with ThreadPoolExecutor(5) as p: r = list(p.map(lambda _: one(x), range(N)))
    res[k] = r; print(f"{k:16} ok {sum(a['ok'] for a in r)}/{N}  median {st.median(a['s'] for a in r)} s  tokens {st.median(a['tok'] for a in r)} (max {max(a['tok'] for a in r)})  cut off {sum(a['finish']=='length' for a in r)}  answer chars {st.median(len(a['content']) for a in r)}", flush=True)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)

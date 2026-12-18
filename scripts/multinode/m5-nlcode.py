#!/usr/bin/env python3
"""Single-user and multi-user speed on an OpenAI-compatible server, Dutch prose and code apart, thinking off.
Tokens from usage.completion_tokens. Unique prompts per run (no prefix-cache hits). Greedy (T=0) and T=0.6.
Usage: BENCH_URL=http://127.0.0.1:8093 m5-nlcode.py MODEL OUT.json"""
import json, os, statistics as st, sys, threading, time, urllib.request
BASE, MODEL, OUT = os.environ.get("BENCH_URL", "http://127.0.0.1:8093"), sys.argv[1], sys.argv[2]
P = {"nl": "Leg in ongeveer 400 woorden uit hoe een warmtepomp werkt voor een huiseigenaar zonder technische kennis.",
     "code": "Write a complete Python class implementing an LRU cache with TTL, type hints, docstrings and pytest unit tests."}
def one(p, temp, n=512):
    b = {"model": MODEL, "messages": [{"role": "user", "content": f"[{time.time_ns()}] {p}"}], "max_tokens": n, "temperature": temp,
         "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    q = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; u = None; txt = ""
    with urllib.request.urlopen(q, timeout=900) as r:
        for raw in r:
            l = raw.decode("utf-8", "ignore").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            c = json.loads(l[5:]); u = c.get("usage") or u
            for ch in c.get("choices") or []:
                d = ch.get("delta") or {}; s = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if s and first is None: first = time.perf_counter()
                txt += s
    end = time.perf_counter(); n = u["completion_tokens"]
    return {"n": n, "ttft": round(first - t0, 3), "tps": round((n - 1) / (end - first), 1), "text": txt}
res = {}
for k, p in P.items():
    for temp in (0.0, 0.6):
        one(p, temp, 64)
        r = [one(p, temp) for _ in range(3)]; m = st.median(x["tps"] for x in r)
        res[f"{k}-T{temp}"] = {"median_tps": m, "runs": r}; print(f"1 user {k:4} T={temp}: {m} t/s  (min {min(x['tps'] for x in r)}, max {max(x['tps'] for x in r)}, ttft {r[0]['ttft']}s)", flush=True)
for k, p in P.items():
    for lvl in (4, 8, 16):
        out = [None] * lvl
        def go(i):
            try: out[i] = one(p, 0.6)
            except Exception as e: out[i] = {"error": str(e)[:150]}
        th = [threading.Thread(target=go, args=(i,)) for i in range(lvl)]; t0 = time.perf_counter()
        [t.start() for t in th]; [t.join() for t in th]; w = time.perf_counter() - t0
        ok = [x for x in out if "n" in x]; agg = round(sum(x["n"] for x in ok) / w, 1)
        res[f"{k}-{lvl}users"] = {"total_tps": agg, "failed": lvl - len(ok), "per_user": round(st.median(x["tps"] for x in ok), 1) if ok else None, "runs": out}
        print(f"{lvl:2} users {k:4}: total {agg} t/s, per user {res[f'{k}-{lvl}users']['per_user']}, failed {lvl-len(ok)}", flush=True)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)

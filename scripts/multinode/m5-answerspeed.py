#!/usr/bin/env python3
"""Speed of the visible ANSWER only (reasoning timed apart), because Mistral 5 keeps reasoning with enable_thinking=false.
Answer tokens are counted with /tokenize. Usage: BENCH_URL=... m5-answerspeed.py MODEL OUT.json"""
import json, os, statistics as st, sys, time, urllib.request
BASE, MODEL, OUT = os.environ.get("BENCH_URL", "http://127.0.0.1:8093"), sys.argv[1], sys.argv[2]
CAP = int(os.environ.get("CAP", 0)); TEMPS = [float(x) for x in os.environ.get("TEMPS", "0,0.6,1").split(",")]
P = {"nl": "Leg in ongeveer 400 woorden uit hoe een warmtepomp werkt voor een huiseigenaar zonder technische kennis.",
     "nl2": "Schrijf een nieuwsbericht van ongeveer 400 woorden over een gemeente die een nieuwe fietsbrug opent.",
     "code": "Write a complete Python class implementing an LRU cache with TTL, type hints, docstrings and pytest unit tests."}
def post(path, b): return urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900)
def cnt(t): return json.load(post("/tokenize", {"model": MODEL, "prompt": t}))["count"] if t else 0
def one(p, temp):
    b = {"model": MODEL, "messages": [{"role": "user", "content": f"[{time.time_ns()}] {p}"}], "max_tokens": 8000, "temperature": temp,
         "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low"}
    if CAP: b["thinking_token_budget"] = CAP
    t0 = time.perf_counter(); s = {"reasoning_content": ["", None], "content": ["", None]}; u = {}; fin = None
    with post("/v1/chat/completions", b) as r:
        for raw in r:
            l = raw.decode("utf-8", "ignore").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            c = json.loads(l[5:]); u = c.get("usage") or u
            for ch in c.get("choices") or []:
                fin = ch.get("finish_reason") or fin
                for k in s:
                    if (ch.get("delta") or {}).get(k): s[k][1] = s[k][1] or time.perf_counter(); s[k][0] += ch["delta"][k]
    end = time.perf_counter(); n = cnt(s["content"][0]); a = s["content"][1]
    return {"answer_tokens": n, "answer_tps": round((n - 1) / (end - a), 1) if a and n > 1 else None, "wait_for_answer_s": round(a - t0, 2) if a else None,
            "total_tokens": u.get("completion_tokens"), "finish": fin, "answer": s["content"][0]}
res = {}
for k, p in P.items():
    for temp in TEMPS:
        r = [one(p, temp) for _ in range(3)]; res[f"{k}-T{temp}"] = r; v = [x["answer_tps"] for x in r if x["answer_tps"]]
        print(f"{k:4} T={temp}: answer {st.median(v) if v else None} t/s, answer starts after {st.median(x['wait_for_answer_s'] or 0 for x in r)} s, tokens answer/total {r[0]['answer_tokens']}/{r[0]['total_tokens']}, finish {[x['finish'] for x in r]}", flush=True)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)

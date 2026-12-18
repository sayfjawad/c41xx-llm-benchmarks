#!/usr/bin/env python3
"""Speed for Mistral 5 on llama-server. Decode/prefill from the server's own `timings`; aggregate over wall time.
Usage: m5-speed.py <port> <out.json> <decode|prefill|users> [sizes/levels,comma]"""
import json, sys, threading, time, urllib.request
PORT, OUT, MODE = sys.argv[1:4]; ARG = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else []
WORDS = ("De gemeente publiceerde een rapport over de bereikbaarheid van het centrum, het parkeerbeleid, "
         "de fietsroutes en de plannen voor nieuwe woningen aan de rand van de stad.").split()
P = {"nl": "Leg in ongeveer 300 woorden uit hoe een warmtepomp werkt voor een huiseigenaar.",
     "code": "Write a Python class implementing an LRU cache with TTL, type hints and unit tests."}
def ask(content, n):
    b = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0,
         "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "low"}}
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=7200)); t = r["timings"]
    return {"prompt_n": t["prompt_n"], "prefill_tps": round(t["prompt_per_second"], 1), "n": t["predicted_n"],
            "decode_tps": round(t["predicted_per_second"], 1), "draft_n": t.get("draft_n"), "draft_ok": t.get("draft_n_accepted")}
rows = []
if MODE == "decode":
    for k, p in P.items():
        for i in range(3): rows.append({"kind": k, **ask(p, 400)})
elif MODE == "prefill":
    for s in ARG:
        txt = " ".join(WORDS[i % len(WORDS)] + (f" ({i})" if i % 50 == 0 else "") for i in range(int(s / 1.35)))
        rows.append(ask(txt + "\n\nVat dit samen in één zin.", 64))
else:
    for lvl in ARG:
        res = [None] * lvl
        def go(i): res[i] = ask(f"[sessie {lvl}-{i}] " + P["nl"], 300)
        th = [threading.Thread(target=go, args=(i,)) for i in range(lvl)]; t0 = time.time()
        [t.start() for t in th]; [t.join() for t in th]; w = time.time() - t0; ok = [r for r in res if r]
        rows.append({"users": lvl, "failed": lvl - len(ok), "wall_s": round(w, 1), "total_tps": round(sum(r["n"] for r in ok) / w, 1),
                     "per_user_tps": sorted(r["decode_tps"] for r in ok)[len(ok) // 2] if ok else None})
for r in rows: print(json.dumps(r), flush=True)
json.dump(rows, open(OUT, "w"), indent=1)

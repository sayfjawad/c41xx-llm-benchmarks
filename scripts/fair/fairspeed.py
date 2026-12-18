#!/usr/bin/env python3
"""Speed per mode, same prompts for both models, T=0.6. Reports what a user notices: wait for the answer, answer speed, time to finished answer.
Usage: fairspeed.py nano|qwen OUT.json MODE [MODE..]   ('long' as a mode: reading speed on unique long texts)"""
import json, os, statistics as st, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fairgen import count, gen
FAM, OUT, MODES = sys.argv[1], sys.argv[2], sys.argv[3:]
P = {"nl": "Leg in ongeveer 400 woorden uit hoe een warmtepomp werkt voor een huiseigenaar zonder technische kennis.",
     "nl2": "Schrijf een nieuwsbericht van ongeveer 400 woorden over een gemeente die een nieuwe fietsbrug opent.",
     "code": "Write a complete Python class implementing an LRU cache with TTL, type hints, docstrings and pytest unit tests."}
F = "De vergadering besprak de kwartaalcijfers, de planning van het wagenpark, het ziekteverzuim per regio en de voortgang van de ERP-migratie. "
def one(mode, p, n=16000):
    o = gen(FAM, mode, [{"role": "user", "content": f"[{time.time_ns()}] {p}"}], n, 0.6); a = count(FAM, o["content"]); fa = o["first_answer"]
    return {"answer_tokens": a, "total_tokens": o["completion_tokens"], "prompt_tokens": o["prompt_tokens"], "wait_s": round(fa - o["t0"], 2) if fa else None, "done_s": round(o["end"] - o["t0"], 2),
            "answer_tps": round((a - 1) / (o["end"] - fa), 1) if fa and a > 20 else None, "finish": o["finish"], "answer": o["content"], "thinking_tail": o["reasoning"][-1500:]}
med = lambda r, k: round(st.median([x[k] for x in r if x.get(k) is not None] or [0]), 1)
res = {}
for mode in MODES:
    if mode == "long":
        for chars in (140000, 560000, 1060000):
            while True:
                try: r = one("off", F * (chars // len(F)) + "\n\nVat dit in één zin samen.", 60); break
                except Exception as e:   # does not fit the window (Qwen needs more tokens for the same text): shorter text
                    if chars < 300000: r = {"error": str(e)[:200]}; break
                    chars = int(chars * 0.85)
            res[f"long-{chars}"] = r
            if "error" in r: print("long failed", r, flush=True); continue
            print(f"long {chars} chars: {r['prompt_tokens']} tokens, answer starts after {r['wait_s']} s = {r['prompt_tokens']/(r['wait_s'] or 1e9):.0f} t/s read", flush=True)
        continue
    one(mode, P["nl"]); row = {}
    for k, p in P.items():
        r = [one(mode, p) for _ in range(3)]; row[k] = r
        print(f"{mode:7} 1 user {k:4}: waits {med(r,'wait_s')} s, answer {med(r,'answer_tps')} t/s, done after {med(r,'done_s')} s, tokens answer/total {med(r,'answer_tokens')}/{med(r,'total_tokens')}, cut {sum(x['finish']=='length' for x in r)}", flush=True)
    for lvl in (4, 8, 16):
        out = [None] * lvl; ks = ["nl", "code", "nl2", "code"]
        def go(i):
            try: out[i] = one(mode, P[ks[i % 4]])
            except Exception as e: out[i] = {"error": str(e)[:200]}
        th = [threading.Thread(target=go, args=(i,)) for i in range(lvl)]; t0 = time.perf_counter(); [t.start() for t in th]; [t.join() for t in th]; w = time.perf_counter() - t0
        ok = [x for x in out if "error" not in x]; row[f"u{lvl}"] = {"wall_s": round(w, 1), "failed": lvl - len(ok), "runs": out, "answer_tps_total": round(sum(x["answer_tokens"] for x in ok) / w, 1), "all_tps_total": round(sum(x["total_tokens"] for x in ok) / w, 1)}
        print(f"{mode:7} {lvl:2} users: answers {row[f'u{lvl}']['answer_tps_total']} t/s total (with thinking {row[f'u{lvl}']['all_tps_total']}), typical wait {med(ok,'wait_s')} s, done {med(ok,'done_s')} s, all done {w:.1f} s, failed {lvl-len(ok)}", flush=True)
    res[mode] = row; json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)

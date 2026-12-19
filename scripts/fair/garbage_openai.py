"""Same 48 Dutch prompts as run 6b/7, against any OpenAI-compatible server (Strata, llama.cpp, ...). Standard library only; prints JSON.
Usage: python3 garbage_openai.py URL [N] [EFFORT] [PARALLEL] > out.json     Summary goes to stderr."""
import json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = sys.argv[1]; N = int((sys.argv[2:] + ["48"])[0]); EFFORT = (sys.argv[3:] + ["off"])[0]; PAR = int((sys.argv[4:] + ["1"])[0])
P = ["Leg in ongeveer 400 woorden uit hoe een warmtepomp werkt voor een huiseigenaar zonder technische kennis.",
     "Schrijf een nieuwsbericht van ongeveer 400 woorden over een gemeente die een nieuwe fietsbrug opent."]
CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"); REP = re.compile(r"(\S{1,12}?)\1{14,}")
def bad(t):
    m = [x for x in REP.finditer(t) if re.search(r"\w", x.group(1))]; return [len(CJK.findall(t)), m[0].group(1) if m else ""]
def call(path, body=None):
    r = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=300))
MODEL = call("/v1/models")["data"][0]["id"]
def one(i):
    t = time.time()
    try:
        o = call("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": f"[{i}] {P[i % 2]}"}], "max_tokens": 3000, "temperature": 0.6, "top_p": 0.95, "reasoning_effort": EFFORT})
    except Exception as e: return {"error": str(e)[:200]}
    c = o["choices"][0]; a = c["message"].get("content") or ""
    return {"answer": a, "finish": c.get("finish_reason"), "tokens": o["usage"]["completion_tokens"], "reasoning_chars": len(c["message"].get("reasoning_content") or ""), "tps": o["usage"]["completion_tokens"] / (time.time() - t), "bad": bad(a)}
with ThreadPoolExecutor(PAR) as p: r = list(p.map(one, range(1, N + 1)))
ok = [x for x in r if "error" not in x]; json.dump({"model": MODEL, "effort": EFFORT, "answers": r}, sys.stdout, ensure_ascii=False, indent=1)
print(f"{MODEL}: {len(ok)} answers, with Chinese characters {sum(x['bad'][0] > 0 for x in ok)}, endless repeat {sum(bool(x['bad'][1]) for x in ok)}, empty {sum(not x['answer'] for x in ok)}, errors {len(r)-len(ok)}, median {sorted(x['tps'] for x in ok)[len(ok)//2] if ok else 0:.0f} t/s", file=sys.stderr)

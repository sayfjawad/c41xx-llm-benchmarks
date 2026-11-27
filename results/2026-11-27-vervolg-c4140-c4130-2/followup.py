"""Vervolgvraag-test: hetzelfde lange document twee keer, met een andere slotvraag.
Meet de tijd tot het eerste token van beide verzoeken (koud en met prefix-cache).
gebruik: followup.py MODEL OUT.json DOEL_TOKENS"""
import json, os, sys, time, urllib.request

model, out, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
BASE = os.environ.get("BENCH_URL", "http://127.0.0.1:8090")
D = os.environ.get("REPO_DIR", "/tmp/tp/repo")
parts = [open(f"{D}/corpus.txt").read(), open(f"{D}/java-corpus.txt").read()]
both = parts[0] + parts[1]
doc = both * (int(target * 3.6) // len(both) + 1)  # ruwe schatting: 3,6 tekens per token
doc = doc[: int(target * 3.6)]


def ask(q):
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 64,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"{doc}\n\n===== EINDE =====\n{q}"}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=14400) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += piece
    return {"ttft_s": round(ttft or -1, 2), "total_s": round(time.time() - t0, 2), "usage": usage, "answer": text}


res = {"model": model, "target_tokens": target,
       "first": ask("Noem in één zin de programmeertaal van het eerste bestand."),
       "followup": ask("Noem in één zin de programmeertaal van het laatste bestand.")}
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
print("first ttft", res["first"]["ttft_s"], "s, prompt", res["first"]["usage"].get("prompt_tokens"),
      "| followup ttft", res["followup"]["ttft_s"], "s, cached", (res["followup"]["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))

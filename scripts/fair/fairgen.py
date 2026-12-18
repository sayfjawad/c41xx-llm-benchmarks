"""Same thinking modes for Mistral 5 Nano (1CatRT) and Qwen3.8-27B (1Cat-vLLM), so both are measured alike.
  off   no thinking at all. Nano: empty [THINK][/THINK] pre-filled (enable_thinking=false does NOT stop it). Qwen: enable_thinking=false.
  capN  think at most N tokens, then answer, in two calls so that speculation stays on (second call reuses the prefix cache)
  low / high   Nano reasoning_effort, uncapped
  on    Qwen enable_thinking=true, uncapped
Qwen4 ("qwen4") has effort levels like Nano: off, capN (effort low), low, high.
Requests with tools go through the normal chat API (Nano off/capN: thinking_token_budget; Qwen capN: thinking on, uncapped)."""
import json, time, urllib.request
CFG = {"nano": {"url": "http://127.0.0.1:8093", "model": "mistral-5-nano"}, "qwen": {"url": "http://127.0.0.1:8090", "model": "qwen3.8-27b"},
       "qwen4": {"url": "http://127.0.0.1:8090", "model": "qwen4-35b"}}
def _text(c): return c if isinstance(c, str) else "".join(p.get("text", "") for p in (c or []))
def render(fam, msgs, think):
    if fam == "nano":
        s = "<s>" + ('[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS]' if think else "")
        for m in msgs:
            t = _text(m["content"]); s += {"system": f"[SYSTEM_PROMPT]{t}[/SYSTEM_PROMPT]", "user": f"[INST]{t}[/INST]", "assistant": f"{t}</s>"}[m["role"]]
        return s + ("[THINK]" if think else "[THINK][/THINK]")
    if fam == "qwen4":   # 1CatRT render_qwen4_chat / encoding_qwen4.py
        return "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n" + "".join(f"<|im_start|>{m['role']}\n{_text(m['content'])}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n<think>"
    return "".join(f"<|im_start|>{m['role']}\n{_text(m['content']).strip()}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n<think>\n"
def stream(fam, path, body):
    c = CFG[fam]; body = {"model": c["model"], "stream": True, "stream_options": {"include_usage": True}, **body}
    rq = urllib.request.Request(c["url"] + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    o = {"reasoning": "", "content": "", "usage": {}, "finish": None, "first": None, "first_answer": None}
    with urllib.request.urlopen(rq, timeout=3600) as r:
        for raw in r:
            l = raw.decode("utf-8", "ignore").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            d = json.loads(l[5:]); o["usage"] = d.get("usage") or o["usage"]
            if d.get("error"): raise RuntimeError(str(d["error"])[:300])
            for ch in d.get("choices") or []:
                o["finish"] = ch.get("finish_reason") or o["finish"]; dl = ch.get("delta") or {}; now = time.perf_counter()
                th = dl.get("reasoning_content") or dl.get("reasoning") or ""; tx = dl.get("content") or ch.get("text") or ""
                if (th or tx) and o["first"] is None: o["first"] = now
                if tx and o["first_answer"] is None: o["first_answer"] = now
                o["reasoning"] += th; o["content"] += tx
    o["end"] = time.perf_counter(); return o
def count(fam, t):
    if not t: return 0
    c = CFG[fam]; return json.load(urllib.request.urlopen(urllib.request.Request(c["url"] + "/tokenize", json.dumps({"model": c["model"], "prompt": t}).encode(), {"Content-Type": "application/json"}), timeout=120))["count"]
def gen(fam, mode, msgs, max_tokens, temperature, extra=None):
    s = {"temperature": temperature, **(extra or {})}; t0 = time.perf_counter(); wasted = 0
    if mode.startswith("cap"):
        cap = int(mode[3:]); close = "[/THINK]" if fam == "nano" else "</think>"; p = render(fam, msgs, True)
        a = stream(fam, "/v1/completions", {"prompt": p, "max_tokens": cap, "stop": [close], **s}); think = a["content"].split(close)[0]
        tail = close if fam in ("nano", "qwen4") else ("" if think.endswith("\n") else "\n") + close + "\n\n"
        o = stream(fam, "/v1/completions", {"prompt": p + think + tail, "max_tokens": max(max_tokens - cap, 1), **s})
        o["reasoning"] = think; o["first"] = a["first"]; o["cut"] = a["finish"] == "length"
        pt, ct = a["usage"]["prompt_tokens"], a["usage"]["completion_tokens"] + o["usage"]["completion_tokens"]
    else:
        if fam == "nano" and mode == "off": o = stream(fam, "/v1/completions", {"prompt": render(fam, msgs, False), "max_tokens": max_tokens, **s})
        else:
            k = {"reasoning_effort": mode} if fam == "nano" or (fam == "qwen4" and mode != "off") else {"chat_template_kwargs": {"enable_thinking": mode == "on"}}
            o = stream(fam, "/v1/chat/completions", {"messages": msgs, "max_tokens": max_tokens, **s, **k})
        pt, ct = o["usage"]["prompt_tokens"], o["usage"]["completion_tokens"]
    for x in ("<|im_end|>", "</s>"): o["content"] = o["content"].replace(x, "")
    o["content"] = o["content"].lstrip("\n"); o["prompt_tokens"], o["completion_tokens"], o["t0"] = pt, ct, t0; return o

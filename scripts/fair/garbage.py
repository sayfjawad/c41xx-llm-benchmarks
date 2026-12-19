"""Find broken output in saved speed-test answers: CJK characters in Dutch/English answers, or the same short piece repeated 15+ times."""
import glob, json, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-18-fair-c4140"
KS = ["nl", "code", "nl2", "code"]; CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"); REP = re.compile(r"(\S{1,12}?)\1{14,}")
def bad(t):
    m = [x for x in REP.finditer(t) if re.search(r"\w", x.group(1))]
    return (len(CJK.findall(t)), m[0].group(1) if m else "")
if __name__ == "__main__":
    for f in sorted(glob.glob(D + "/**/*speed.json", recursive=True)):
        for mode, d in json.load(open(f)).items():
            if mode.startswith("long"): continue
            L = [(k, x) for k in ("nl", "nl2", "code") for x in d.get(k, [])] + [(f"{KS[i%4]}/u{u}", x) for u in (4, 8, 16) for i, x in enumerate(d.get(f"u{u}", {}).get("runs", []))]
            hits = [(k, x["finish"], *bad(x.get("answer", ""))) for k, x in L if any(bad(x.get("answer", "")))]
            print(f"{f.split('/')[-2]+'/'+f.split('/')[-1]:40} {mode:7} answers {len(L)}, broken {len(hits)} {hits[:6]}")

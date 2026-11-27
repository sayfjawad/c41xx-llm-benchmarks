"""Praktijktest: 3 x 10 controleerbare vragen + 1 open architectuurvraag over corpus.txt. gebruik: bench_repo.py MODEL OUT.json"""
import sys,json,time,re,urllib.request
import os
model,out=sys.argv[1],sys.argv[2]
BASE=os.environ.get("BENCH_URL","http://127.0.0.1:8090"); D=os.environ.get("REPO_DIR","/tmp/tp/repo")
def ask(prompt,n):
    b={"model":model,"messages":[{"role":"user","content":f"Hieronder de documentatie en code van een softwareproject.\n{corpus}\n\n===== EINDE =====\n{prompt}"}],"max_tokens":n,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=7200))
    return r["choices"][0]["message"].get("content") or "",r.get("usage",{}),time.time()-t
ALL={}
for naam,pre in (("python",""),("java","java-")):
    if not os.path.exists(f"{D}/{pre}corpus.txt"): continue
    corpus=open(f"{D}/{pre}corpus.txt").read(); Q=json.load(open(f"{D}/{pre}questions.json"))
    res={"model":model,"batches":[],"score":0,"n":len(Q)}
    for i in range(0,len(Q),10):
        B=Q[i:i+10]
        txt,u,s=ask("Beantwoord elke vraag kort op één regel, in het formaat 'N: antwoord'.\n"+"\n".join(f"{j+1}: {q['q']}" for j,q in enumerate(B)),1500)
        lines={int(m.group(1)):m.group(2) for m in re.finditer(r"^\W*(?:N\s*[:.)]\s*)?(\d+)\s*[:.)]\s*(.+)$",txt,re.M)}
        ok=[q["a"].lower() in lines.get(j+1,"").lower() for j,q in enumerate(B)]
        res["score"]+=sum(ok); res["batches"].append({"ok":ok,"seconds":s,"usage":u,"answer":txt}); print("batch",i//10+1,sum(ok),"/",len(B),f"{s:.0f}s",u.get("prompt_tokens"),flush=True)
    txt,u,s=ask("Beschrijf de architectuur van dit systeem: de componenten, hoe een opname van upload tot notulen stroomt, en de drie grootste technische risico's die je in de code ziet, met bestandsnamen.",3000)
    res["architectuur"]={"seconds":s,"usage":u,"answer":txt}
    ALL[naam]=res
    json.dump(ALL,open(out,"w"),indent=1,ensure_ascii=False); print("SCORE",naam+":",res["score"],"/",res["n"],flush=True)


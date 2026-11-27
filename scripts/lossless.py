import sys,json,urllib.request
model,out=sys.argv[1],sys.argv[2]
Q=["Schrijf een Python-functie die priemgetallen tot n geeft.","Leg in 5 zinnen uit wat NVLink is.","Tel van 1 tot 60, gescheiden door komma's.","Wat is 128*47? Reken stap voor stap."]
A=[]
for q in Q:
    b=json.dumps({"model":model,"messages":[{"role":"user","content":q}],"max_tokens":300,"temperature":0,"seed":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    A.append(json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=900))["choices"][0]["message"]["content"])
json.dump(A,open(out,"w"))

import sys,csv,glob,os
f=sorted(glob.glob('/data/testplan/*/burnin-*/telemetry.csv'))[-1]
R=[[c.strip() for c in r] for r in csv.reader(open(f))][1:]
R=[r for r in R if len(r)>10]
for g in "0123":
    x=[r for r in R if r[1]==g]; t=[int(r[2]) for r in x]
    th=sum(r[7]=="Active" or r[8]=="Active" for r in x); pb=sum(r[9]=="Active" for r in x)
    w=sum(float(r[4].split()[0]) for r in x[3:])/max(1,len(x[3:]))
    print(f"GPU{g}: nu {t[-1]}C, max {max(t)}C, gem {w:.0f}W, {x[-1][5]}, thermisch={th}, powerbrake={pb}")

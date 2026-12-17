import pandas as pd, numpy as np, re, os, sys, time, string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from amte import GRID
t=pd.read_csv("data/Tweets.csv"); y=t.airline_sentiment.values
toks=[s.split() for s in t.text.astype(str)]
isPII=lambda w: w.startswith("@") or w.startswith("http") or any(ch.isdigit() for ch in w)
pii=[[isPII(w) for w in s] for s in toks]
def rnd_like(w,rng): return "".join(rng.choice(list(string.ascii_lowercase),len(w)))
def mask(arm,theta,rng):
    out=[]
    for s,p in zip(toks,pii):
        r=[]
        for w,ip in zip(s,p):
            elig = True if arm=="ALL_RCR" else ip
            if elig and rng.random()<theta:
                r.append("<PII>" if arm=="PII_GEN" else rnd_like(w,rng))
            else: r.append(w)
        out.append(" ".join(r))
    return out
def exposure(masked):   # fraction of originally identifier-like tokens still present verbatim
    k=n=0
    for s,m,p in zip(toks,masked,pii):
        mt=m.split()
        for w,a,ip in zip(s,mt,p):
            if ip: n+=1; k+= (w==a)
    return k/n
def cv(texts):
    pipe=make_pipeline(TfidfVectorizer(max_features=5000,lowercase=True),LogisticRegression(max_iter=1000,random_state=42))
    sc=[]
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(texts,y):
        X=np.array(texts,dtype=object)
        pipe.fit(X[tr],y[tr]); sc.append(f1_score(y[te],pipe.predict(X[te]),average="weighted"))
    return float(np.mean(sc)),float(np.std(sc,ddof=1))
out="results/twitter_sweep.csv"; budget=int(sys.argv[1]); t0=time.time()
done=set(); 
if os.path.exists(out):
    o=pd.read_csv(out); done=set(zip(o.arm,o.theta,o.seed))
tasks=[("NONE",0.0,0)]+[(a,th,s) for s in (0,1,2) for th in GRID for a in ("ALL_RCR","PII_RCR","PII_GEN")]
left=0
for a,th,s in tasks:
    if (a,th,s) in done: continue
    if time.time()-t0>budget: left+=1; continue
    st=time.time(); rng=np.random.default_rng(1000*s+int(th*100))
    m=[" ".join(x) for x in toks] if a=="NONE" else mask(a,th,rng)
    f1,sd=cv(m); ex=1.0 if a=="NONE" else exposure(m)
    pd.DataFrame([dict(arm=a,theta=th,seed=s,f1=f1,f1_sd=sd,exposure=ex,secs=round(time.time()-st,1))]).to_csv(out,mode="a",header=not os.path.exists(out),index=False)
    print(a,th,s,round(f1,4),round(ex,3),round(time.time()-st,1),flush=True)
print("TASKS LEFT:",left)

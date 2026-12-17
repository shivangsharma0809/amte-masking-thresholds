"""Shared Twitter loading, masking and CV helpers (used by run_twitter.py and run_twitter_control.py)."""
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

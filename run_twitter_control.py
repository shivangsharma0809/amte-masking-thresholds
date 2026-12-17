"""Matched-count control for the Twitter experiment (RND-MATCH arm).

PII-RCR masks each identifier-like token with probability theta. RND-MATCH masks the
SAME expected number of tokens, but chooses them among NON-identifier tokens
(probability theta * n_pii / n_nonpii), replacing each by a random string of equal
length. Identifier exposure therefore stays 1. Comparing PII-RCR with RND-MATCH at
equal theta separates WHICH tokens are masked from HOW MANY.
Usage: python run_twitter_control.py <time budget in seconds>"""
import pandas as pd, numpy as np, os, sys, time
from amte import GRID
import run_twitter_lib as T

out = "results/twitter_control_sweep.csv"; budget = int(sys.argv[1]); t0 = time.time()
n_pii = sum(sum(p) for p in T.pii); n_all = sum(len(p) for p in T.pii); ratio = n_pii / (n_all - n_pii)
print(f"identifier-like tokens {n_pii}/{n_all} = {n_pii/n_all:.4f}; non-identifier masking ratio {ratio:.4f}")
done = set()
if os.path.exists(out):
    o = pd.read_csv(out); done = set(zip(o.arm, o.theta, o.seed))
tasks = [("RND_MATCH", th, s) for s in (0, 1, 2) for th in GRID]
left = 0
for a, th, s in tasks:
    if (a, th, s) in done: continue
    if time.time() - t0 > budget: left += 1; continue
    st = time.time(); rng = np.random.default_rng(1000 * s + int(th * 100))
    p = th * ratio; masked = []; nm = 0
    for toks, pii in zip(T.toks, T.pii):
        r = []
        for w, ip in zip(toks, pii):
            if (not ip) and rng.random() < p:
                r.append(T.rnd_like(w, rng)); nm += 1
            else:
                r.append(w)
        masked.append(" ".join(r))
    f1, sd = T.cv(masked); ex = T.exposure(masked)
    pd.DataFrame([dict(arm=a, theta=th, seed=s, f1=f1, f1_sd=sd, exposure=ex, tokens_masked=nm,
                       secs=round(time.time() - st, 1))]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(a, th, s, round(f1, 4), nm, round(time.time() - st, 1), flush=True)
print("TASKS LEFT:", left)

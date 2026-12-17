import os
for _d in ("figures","tables","tables/latex"): os.makedirs(_d, exist_ok=True)
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from amte import GRID
rng=np.random.default_rng(7)
x=np.array(GRID)
BP=[i for i,v in enumerate(x) if 0.20-1e-9<=v<=0.80+1e-9]
def pw_fit(y,b):                       # continuous piecewise-linear, knot at x[b]
    X=np.column_stack([np.ones_like(x),x,np.maximum(x-x[b],0)])
    beta,res,_,_=np.linalg.lstsq(X,y,rcond=None); r=y-X@beta; return beta,(r@r)
def lin_rss(y):
    X=np.column_stack([np.ones_like(x),x]); beta=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@beta; return r@r
def quad_rss(y):
    X=np.column_stack([np.ones_like(x),x,x**2]); beta=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@beta; return r@r
def supF(y):
    r0=lin_rss(y); best=(-1,None,None)
    for b in BP:
        beta,r1=pw_fit(y,b); F=((r0-r1)/1)/(r1/(len(x)-3))
        if F>best[0]: best=(F,b,beta)
    return best
# Monte-Carlo null for sup-F under linear truth + iid normal noise (F is scale/location invariant)
null=np.array([supF(0.5-0.3*x+rng.normal(0,1,len(x)))[0] for _ in range(20000)])
crit=np.quantile(null,0.95); print("sup-F 5% critical value (MC, 19 pts, bp in [0.2,0.8]):",round(crit,2))
def analyse(name,curves):
    rows=[]
    for tech,y in curves.items():
        y=np.asarray(y,float); F,b,beta=supF(y); p=(null>=F).mean()
        slope_after=beta[1]+beta[2]; step=y[0]-y[-1]
        # largest 0.10-wide drop (2 grid steps)
        d2=max(y[i]-y[i+2] for i in range(len(y)-2))
        aic_pw=len(x)*np.log(pw_fit(y,b)[1]/len(x))+2*4; aic_q=len(x)*np.log(quad_rss(y)/len(x))+2*3
        rows.append(dict(dataset=name,technique=tech,supF=round(F,1),p_MC=round(p,4),knot=x[b],slope_before=round(beta[1],3),
            slope_after=round(slope_after,3),max_drop_per_0p10=round(d2,3),total_drop=round(step,3),
            AIC_pw_minus_quad=round(aic_pw-aic_q,1)))
    return rows
R=[]
curves={}
for nm,f,seedsel in [("adult_r1","results/adult_sweep.csv",None),("adult_r2","results/adult_r2_sweep.csv",None),("heart","results/heart_sweep.csv",None)]:
    d=pd.read_csv(f); d=d[d.technique!="EXACT"]
    g=d.groupby(["technique","theta"]).f1.mean().unstack(0); curves[nm]=g
    R+=analyse(nm,{t:g[t].values for t in g.columns})
t=pd.read_csv("results/twitter_sweep.csv")
if os.path.exists("results/twitter_control_sweep.csv"): t=pd.concat([t,pd.read_csv("results/twitter_control_sweep.csv")],ignore_index=True)
t=t[t.arm!="NONE"]; g=t.groupby(["arm","theta"]).f1.mean().unstack(0); curves["twitter"]=g
R+=analyse("twitter",{a:g[a].values for a in g.columns})
S=pd.DataFrame(R); S.to_csv("tables/changepoint.csv",index=False); print(S.to_string(index=False))
# Pareto-style table: best utility subject to risk <= Rmax (tabular sets), per technique
rows=[]
for nm,f in [("adult_r1","results/adult_sweep.csv"),("adult_r2","results/adult_r2_sweep.csv"),("heart","results/heart_sweep.csv")]:
    d=pd.read_csv(f); base=d[d.technique=="EXACT"].f1.mean(); d=d[d.technique!="EXACT"]
    d=d.groupby(["technique","theta"])[["f1","risk"]].mean().reset_index()
    for Rmax in (0.20,0.10,0.05):
        for tech,gg in d.groupby("technique"):
            ok=gg[gg.risk<=Rmax]
            rows.append(dict(dataset=nm,Rmax=Rmax,technique=tech,best_f1=round(ok.f1.max(),3) if len(ok) else np.nan,
                             theta_at_best=ok.loc[ok.f1.idxmax(),"theta"] if len(ok) else np.nan,baseline=round(base,3)))
P=pd.DataFrame(rows); P.to_csv("tables/pareto.csv",index=False)
print(P.pivot_table(index=["dataset","Rmax"],columns="technique",values="best_f1").to_string())
# Figures
col={"GEN":"tab:blue","KANON":"tab:green","PERT":"tab:orange","RCR":"tab:red"}
fig,ax=plt.subplots(1,3,figsize=(15,4))
for a,nm,tt in zip(ax,["adult_r1","adult_r2","heart"],["Adult – QIs only","Adult – QIs + predictive attributes","Heart disease (n=302)"]):
    for te in curves[nm].columns: a.plot(x,curves[nm][te],label=te,color=col[te],marker="o",ms=3)
    a.set_title(tt); a.set_xlabel("Masking intensity θ"); a.set_ylabel("Weighted F1"); a.set_ylim(0.65,0.88); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig("figures/fig_utility.png",dpi=200); plt.close()
fig,ax=plt.subplots(1,3,figsize=(15,4))
for a,nm,f,tt in zip(ax,["adult_r1","adult_r2","heart"],["results/adult_sweep.csv","results/adult_r2_sweep.csv","results/heart_sweep.csv"],["Adult – QIs only","Adult – QIs + predictive","Heart disease"]):
    d=pd.read_csv(f); d=d[d.technique!="EXACT"].groupby(["technique","theta"])[["f1","risk"]].mean().reset_index()
    for te,gg in d.groupby("technique"): a.plot(gg.risk,gg.f1,label=te,color=col[te],marker="o",ms=3,ls="-")
    a.set_xlabel("Linkage risk (lower = more private)"); a.set_ylabel("Weighted F1"); a.set_title(tt); a.set_ylim(0.65,0.88); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig("figures/fig_frontier.png",dpi=200); plt.close()
fig,a=plt.subplots(1,2,figsize=(10,4))
g=curves["twitter"]
for arm in g.columns: a[0].plot(x,g[arm],label=arm,marker="o",ms=3)
a[0].set_xlabel("Masking intensity θ"); a[0].set_ylabel("Weighted F1"); a[0].legend(); a[0].grid(alpha=.3); a[0].set_title("Twitter – utility vs θ")
tx=t.groupby(["arm","theta"])[["f1","exposure"]].mean().reset_index()
for arm,gg in tx.groupby("arm"): a[1].plot(gg.exposure,gg.f1,label=arm,marker="o",ms=3)
a[1].set_xlabel("Identifier exposure (fraction of identifier tokens unmasked)"); a[1].set_ylabel("Weighted F1"); a[1].grid(alpha=.3); a[1].set_title("Twitter – utility vs exposure")
plt.tight_layout(); plt.savefig("figures/fig_twitter.png",dpi=200)

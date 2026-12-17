import os
for _d in ("figures","tables","tables/latex"): os.makedirs(_d, exist_ok=True)
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from amte import GRID
FIGW=float(os.environ.get("AMTE_FIGW","6.5")); ASP2=0.35 if FIGW<6 else 0.40; FIGDIR=os.environ.get("AMTE_FIGDIR","figures"); os.makedirs(FIGDIR,exist_ok=True)
FS=8 if FIGW>=6 else 6.5
plt.rcParams.update({"font.size":FS,"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],"axes.titlesize":FS+0.5,"axes.labelsize":FS,"legend.fontsize":FS-0.5,"xtick.labelsize":FS-0.5,"ytick.labelsize":FS-0.5})
x=np.array(GRID); pct=x
col={"GEN":"#3A7CA5","KANON":"#2E8B57","PERT":"#E08E2B","RCR":"#C8452F"}; mk={"GEN":"o","KANON":"s","PERT":"^","RCR":"D"}
_R=pd.read_csv("results/reference_scores.csv").set_index("dataset")   # written by reference_scores.py
QIREM={k:round(float(_R.loc[d,"qis_removed_f1"]),3) for k,d in (("A","adult_A"),("B","adult_B"),("H","heart"))}
MAJ_TW=round(float(_R.loc["twitter","majority_f1"]),3)
def load(f):
    d=pd.read_csv(f"results/{f}.csv"); base=d[d.technique=="EXACT"].iloc[0]; d=d[d.technique!="EXACT"]; return d,base
D={"A":load("adult_sweep"),"B":load("adult_r2_sweep"),"H":load("heart_sweep")}
titles={"A":"Adult, regime A (QIs only)","B":"Adult, regime B (QIs + predictive)","H":"Heart disease (n = 302)"}
# Figure: utility vs theta
fig,ax=plt.subplots(1,3,figsize=(FIGW,FIGW*0.40),sharey=True)
for a,k in zip(ax,"ABH"):
    d,base=D[k]
    if k=="H":
        a.axhspan(base.f1-base.f1_sd,base.f1+base.f1_sd,color="#DDDDDD",alpha=.6,lw=0,label="Unmasked ± fold SD")
    for t in ["GEN","KANON","PERT","RCR"]:
        g=d[d.technique==t].groupby("theta").f1; m=g.mean(); s=g.std() if k=="H" else None
        if k=="H" and t in("RCR","PERT"): a.errorbar(pct,m.values,yerr=s.values,color=col[t],marker=mk[t],ms=2.5,lw=1,elinewidth=.6,capsize=1.2,label=t)
        else: a.plot(pct,m.values,color=col[t],marker=mk[t],ms=2.5,lw=1,label=t)
    a.axhline(QIREM[k],color="k",ls="--",lw=.8,label="QIs removed")
    a.set_title(titles[k]); a.set_xlabel("Masking intensity θ"); a.set_ylim(0.65,0.89); a.grid(alpha=.3)
ax[0].set_ylabel("Weighted F1"); h,l=ax[0].get_legend_handles_labels(); ax[0].legend(h,l,loc="lower left",ncol=1,frameon=True,framealpha=.9)
plt.tight_layout(); plt.savefig(f"{FIGDIR}/fig_utility.png",dpi=300); plt.close()
# Figure: risk vs utility
fig,ax=plt.subplots(1,3,figsize=(FIGW,FIGW*ASP2),sharey=True)
for a,k in zip(ax,"ABH"):
    d,base=D[k]; g=d.groupby(["technique","theta"])[["f1","risk"]].mean().reset_index()
    for t in ["GEN","KANON","PERT","RCR"]:
        s=g[g.technique==t]; a.plot(s.risk,s.f1,color=col[t],marker=mk[t],ms=2.5,lw=1,label=t)
    a.axhline(QIREM[k],color="k",ls="--",lw=.8,label="QIs removed")
    a.set_title(titles[k]); a.set_xlabel("Linkage risk (lower = more private)"); a.set_ylim(0.65,0.89); a.grid(alpha=.3)
ax[0].set_ylabel("Weighted F1"); h,l=ax[0].get_legend_handles_labels(); ax[0].legend(h,l,loc="lower right",frameon=True,framealpha=.9)
plt.tight_layout(); plt.savefig(f"{FIGDIR}/fig_frontier.png",dpi=300); plt.close()
# Figure: twitter
t=pd.read_csv("results/twitter_sweep.csv"); base=t[t.arm=="NONE"].iloc[0]; t=t[t.arm!="NONE"]
if os.path.exists("results/twitter_control_sweep.csv"): t=pd.concat([t,pd.read_csv("results/twitter_control_sweep.csv")],ignore_index=True)
lab={"ALL_RCR":"ALL-RCR","RND_MATCH":"RND-MATCH (control)","PII_RCR":"PII-RCR","PII_GEN":"PII-GEN"}; tc={"ALL_RCR":"#C8452F","RND_MATCH":"#7A5195","PII_RCR":"#3A7CA5","PII_GEN":"#2E8B57"}; tm={"ALL_RCR":"D","RND_MATCH":"v","PII_RCR":"o","PII_GEN":"s"}
fig,ax=plt.subplots(1,2,figsize=(FIGW,FIGW*(0.30 if FIGW<6 else 0.40)))
for arm in lab:
    g=t[t.arm==arm].groupby("theta"); m=g.f1.mean(); s=g.f1.std(); e=g.exposure.mean()
    ax[0].errorbar(pct,m.values,yerr=s.values,color=tc[arm],marker=tm[arm],ms=2.5,lw=1,elinewidth=.6,capsize=1,label=lab[arm])
    if arm!="RND_MATCH": ax[1].plot(e.values,m.values,color=tc[arm],marker=tm[arm],ms=2.5,lw=1,label=lab[arm])  # RND-MATCH has exposure 1 at every level
for a in ax: a.axhline(MAJ_TW,color="k",ls=":",lw=.8,label="Majority floor"); a.set_ylabel("Weighted F1"); a.grid(alpha=.3); a.set_ylim(0.4,0.85)
ax[0].set_xlabel("Masking intensity θ"); ax[1].set_xlabel("Identifier exposure")
ax[0].legend(loc="lower left",frameon=True,framealpha=.9); plt.tight_layout(); plt.savefig(f"{FIGDIR}/fig_twitter.png",dpi=300); plt.close()
# ---------- tables
def sup_machinery(nsim):
    BP=[i for i,v in enumerate(x) if 0.2-1e-9<=v<=0.8+1e-9]
    def pw(y,b):
        X=np.column_stack([np.ones_like(x),x,np.maximum(x-x[b],0)]); be=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@be; return be,r@r
    def lin(y):
        X=np.column_stack([np.ones_like(x),x]); be=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@be; return r@r
    def supF(y):
        r0=lin(y); best=(-1,0,None)
        for b in BP:
            be,r1=pw(y,b); F=(r0-r1)/(r1/(len(x)-3))
            if F>best[0]: best=(F,b,be)
        return best
    rng=np.random.default_rng(7); null=np.array([supF(0.5-0.3*x+rng.normal(0,1,len(x)))[0] for _ in range(nsim)])
    return supF,null
supF,null=sup_machinery(20000); crit=np.quantile(null,0.95); print("crit",round(crit,2))
rows=[];allc={}
for k in "ABH":
    d,_=D[k]; g=d.groupby(["technique","theta"]).f1.mean().unstack(0)
    for tname in ["GEN","KANON","PERT","RCR"]:
        y=g[tname].values; F,b,be=supF(y); d2=max(y[i]-y[i+2] for i in range(len(y)-2)); sb,sa=be[1],be[1]+be[2]
        rows.append(dict(k=k,t=tname,F=F,p=(null>=F).mean(),knot=x[b],sb=sb,sa=sa,d2=d2,ratio=(-sa)/max(abs(sb),1e-9) if sa<0 else 0.0))
R=pd.DataFrame(rows); R.to_csv("tables/changepoint_20k.csv",index=False)
nm={"A":"Adult A","B":"Adult B","H":"Heart"}
L=["\\begin{table}[t]\\centering\\small","\\caption{Change-point analysis of the 12 tabular utility curves (mean F1 over seeds). sup-$F$ is the maximum $F$ statistic over knots in $[0.20,0.80]$; $p$ is from a Monte-Carlo null distribution (20{,}000 simulations; 5\\% critical value CRITVAL). Slopes are F1 per unit $\\theta$; drop is the largest F1 decrease over any $0.10$ interval. $p$-values are descriptive because the curves are smooth averages.}\\label{tab:cp}".replace("CRITVAL",f"{crit:.2f}"),
 "\\begin{tabular}{llrrrrrr}\\toprule","Data & Tech. & sup-$F$ & $p$ & Knot & Slope before & Slope after & Max drop\\\\\\midrule"]
for r in R.itertuples(): L.append(f"{nm[r.k]} & {r.t} & {r.F:.1f} & {r.p:.3f} & {r.knot:.2f} & {r.sb:.2f} & {r.sa:.2f} & {r.d2:.3f}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]; open("tables/latex/cp.tex","w").write("\n".join(L))
# sensitivity
L=["\\begin{table}[t]\\centering\\small","\\caption{Sensitivity of the cliff count to the drop threshold (slope-ratio criterion $\\ge 3$ fixed). Counts are over the 12 tabular curves.}\\label{tab:sens}","\\begin{tabular}{cl}\\toprule","Drop threshold & Curves classed as a material cliff\\\\\\midrule"]
for thr in (0.025,0.04,0.05,0.055,0.06):
    q=R[(R.d2>=thr)&(R.ratio>=3)]; names=", ".join(f"{nm[r.k]} {r.t}" for r in q.itertuples()) or "none"
    L.append(f"{thr:.3f} & {len(q)} of 12 ({names})\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]; open("tables/latex/sens.tex","w").write("\n".join(L)); print(R[R.d2>=0.04][["k","t","d2","ratio"]])
# pareto
P=pd.read_csv("tables/pareto.csv"); mp={"adult_r1":"Adult A","adult_r2":"Adult B","heart":"Heart"}
L=["\\begin{table}[t]\\centering\\small","\\caption{Best weighted F1 at linkage risk $\\le R_{\\max}$ (maximum over the 19 levels of each technique). Dash: no level reaches that risk. Differences below about 0.005 are within fold-to-fold noise on Adult.}\\label{tab:pareto}","\\begin{tabular}{llrrrrr}\\toprule","Data & $R_{\\max}$ & GEN & KANON & PERT & RCR & Unmasked\\\\\\midrule"]
for (ds,rm),g in P.groupby(["dataset","Rmax"],sort=False):
    v={r.technique:r.best_f1 for r in g.itertuples()}; f=lambda z:"\u2014" if pd.isna(z) else f"{z:.3f}"
    L.append(f"{mp[ds]} & {rm:.2f} & "+" & ".join(f(v.get(t,np.nan)) for t in ["GEN","KANON","PERT","RCR"])+f" & {g.baseline.iloc[0]:.3f}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]; open("tables/latex/pareto_paper.tex","w").write("\n".join(L))

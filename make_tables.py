import os
for _d in ("figures","tables","tables/latex"): os.makedirs(_d, exist_ok=True)
import pandas as pd, numpy as np, sklearn, scipy, numpy, pandas, matplotlib, platform
from amte import GRID
def f3(v): return "--" if pd.isna(v) else f"{v:.3f}"
def sweep_table(csv,caption,label,fname,seed0=True):
    d=pd.read_csv(csv); base=d[d.technique=="EXACT"]
    d=d[d.technique!="EXACT"].groupby(["technique","theta"])[["f1","risk"]].mean().reset_index()
    T=["GEN","KANON","PERT","RCR"]
    L=["\\begin{table}[htbp]\\centering\\small","\\caption{%s}\\label{%s}"%(caption,label),
       "\\begin{tabular}{r|cccc|cccc}\\toprule","& \\multicolumn{4}{c|}{Weighted F1} & \\multicolumn{4}{c}{Linkage risk}\\\\",
       "$\\theta$ & "+" & ".join(T)+" & "+" & ".join(T)+"\\\\\\midrule"]
    for th in GRID:
        row=[f"{th:.2f}"]
        for m in ("f1","risk"):
            for t in T:
                v=d[(d.technique==t)&(np.isclose(d.theta,th))][m].values; row.append(f3(v[0]) if len(v) else "--")
        L.append(" & ".join(row)+"\\\\")
    b=base.iloc[0]
    L+=["\\midrule",f"\\multicolumn{{9}}{{l}}{{Unmasked release: F1 = {b.f1:.3f} (fold SD {b.f1_sd:.3f}), linkage risk = {b.risk:.3f}.}}\\\\","\\bottomrule\\end{tabular}\\end{table}"]
    open(f"tables/latex/{fname}.tex","w").write("\n".join(L))
sweep_table("results/adult_sweep.csv","Adult, regime~A (quasi-identifiers only masked). Single masking seed; mean over 5 CV folds.","tab:adultA","adultA")
sweep_table("results/adult_r2_sweep.csv","Adult, regime~B (quasi-identifiers and predictive attributes masked). Single masking seed.","tab:adultB","adultB")
sweep_table("results/heart_sweep.csv","Heart disease (302 unique patients). Mean over 5 masking seeds (deterministic techniques: one run) and 5 CV folds.","tab:heart","heart")
t=pd.read_csv("results/twitter_sweep.csv"); base=t[t.arm=="NONE"].iloc[0]
if os.path.exists("results/twitter_control_sweep.csv"): t=pd.concat([t,pd.read_csv("results/twitter_control_sweep.csv")],ignore_index=True)
t=t[t.arm!="NONE"].groupby(["arm","theta"])[["f1","exposure"]].mean().reset_index()
A=["ALL_RCR","RND_MATCH","PII_RCR","PII_GEN"]; AE=["ALL_RCR","PII_RCR","PII_GEN"]
L=["\\begin{table}[htbp]\\centering\\small","\\caption{Twitter token masking. Mean over 3 masking seeds and 5 CV folds. Exposure is the fraction of identifier-like tokens left verbatim (RND-MATCH leaves all of them, exposure 1).}\\label{tab:twitter}",
   "\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{r|cccc|ccc}\\toprule","& \\multicolumn{4}{c|}{Weighted F1} & \\multicolumn{3}{c}{Identifier exposure}\\\\","$\\theta$ & ALL-RCR & RND-MATCH & PII-RCR & PII-GEN & ALL-RCR & PII-RCR & PII-GEN\\\\\\midrule"]
for th in GRID:
    row=[f"{th:.2f}"]
    for m,arms in (("f1",A),("exposure",AE)):
        for a in arms:
            v=t[(t.arm==a)&np.isclose(t.theta,th)][m].values; row.append(f3(v[0]))
    L.append(" & ".join(row)+"\\\\")
L+=["\\midrule",f"\\multicolumn{{8}}{{l}}{{Unmasked text: F1 = {base.f1:.3f} (fold SD {base.f1_sd:.3f}), exposure = 1.}}\\\\","\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/twitter.tex","w").write("\n".join(L))
# change-point (all 16 curves; statistics recomputed from unrounded curves, knots from analysis.py,
# wide-window knots from knee_window_sensitivity.py)
c=pd.read_csv("tables/changepoint.csv")
nm={"adult_r1":"Adult A","adult_r2":"Adult B","heart":"Heart","twitter":"Twitter"}
x=np.array(GRID); curves={}
for ds,f in [("adult_r1","results/adult_sweep.csv"),("adult_r2","results/adult_r2_sweep.csv"),("heart","results/heart_sweep.csv")]:
    d=pd.read_csv(f); g=d[d.technique!="EXACT"].groupby(["technique","theta"]).f1.mean().unstack(0)
    for tq in g.columns: curves[(ds,tq)]=g[tq].values.astype(float)
tw=pd.read_csv("results/twitter_sweep.csv")
if os.path.exists("results/twitter_control_sweep.csv"): tw=pd.concat([tw,pd.read_csv("results/twitter_control_sweep.csv")],ignore_index=True)
g=tw[tw.arm!="NONE"].groupby(["arm","theta"]).f1.mean().unstack(0)
for a in g.columns: curves[("twitter",a)]=g[a].values.astype(float)
kw=None
if os.path.exists("tables/knee_window.csv"):
    kw=pd.read_csv("tables/knee_window.csv"); kw=kw[kw.window=="0.10-0.90"].set_index(["dataset","technique"])
def _fit(X,y):
    b=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@b; return b,float(r@r)
def _s(v,dp=2): return f"{v:.{dp}f}".replace("-","$-$")
L=["\\begin{table}[htbp]\\centering\\small",
"\\caption{Change-point analysis of all 16 utility curves (mean F1 over seeds). sup-$F$ is the maximum $F$ statistic over knots in $[0.20,0.80]$; $p$ is from a Monte-Carlo null (20{,}000 simulations; 5\\% critical value 7.93) and is descriptive. Slopes are F1 per unit $\\theta$; drop is the largest F1 decrease over any 0.10 interval. Knot$_{w}$: knot when the search window is widened to $[0.10,0.90]$ (tabular curves). $\\Delta$AIC: one-knot model minus quadratic (negative favors a knot).}\\label{tab:cp}",
"\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{llrrrrrrrr}\\toprule",
"Data & Curve & sup-$F$ & $p$ & Knot & Knot$_{w}$ & Slope before & Slope after & Max drop & $\\Delta$AIC\\\\\\midrule"]
n=len(x)
for _,r in c.iterrows():
    y=curves[(r.dataset,r.technique)]; b=int(np.argmin(abs(x-r.knot)))
    beta,r1=_fit(np.column_stack([np.ones(n),x,np.maximum(x-x[b],0)]),y)
    _,r0=_fit(np.column_stack([np.ones(n),x]),y); _,rq=_fit(np.column_stack([np.ones(n),x,x**2]),y)
    F=(r0-r1)/(r1/(n-3)); aic=(n*np.log(r1/n)+8)-(n*np.log(rq/n)+6); drop=max(y[i]-y[i+2] for i in range(n-2))
    k2=f"{kw.loc[(r.dataset,r.technique)].knot:.2f}" if kw is not None and (r.dataset,r.technique) in kw.index else "\\textemdash"
    L.append(f"{nm[r.dataset]} & {r.technique.replace('_','-')} & {F:.1f} & {r.p_MC:.3f} & {r.knot:.2f} & {k2} & {_s(beta[1])} & {_s(beta[1]+beta[2])} & {drop:.3f} & {_s(aic,1)}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/changepoint.tex","w").write("\n".join(L)+"\n")
# pareto
p=pd.read_csv("tables/pareto.csv")
L=["\\begin{table}[htbp]\\centering\\small","\\caption{Best weighted F1 achievable at linkage risk $\\le R_{\\max}$ (maximum over the 19 grid levels of each technique). `--' = no grid level reaches that risk.}\\label{tab:pareto}",
   "\\begin{tabular}{llrrrrr}\\toprule","Data & $R_{\\max}$ & GEN & KANON & PERT & RCR & Unmasked\\\\\\midrule"]
for (ds,rm),g in p.groupby(["dataset","Rmax"],sort=False):
    v={r.technique:r.best_f1 for r in g.itertuples()}
    L.append(f"{nm[ds]} & {rm:.2f} & "+" & ".join(f3(v.get(t,np.nan)) for t in ["GEN","KANON","PERT","RCR"])+f" & {g.baseline.iloc[0]:.3f}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/pareto.tex","w").write("\n".join(L))
# five-seed check (written by seed_check.py)
if all(os.path.exists(f"tables/seed_summary_{g}.csv") for g in "AB"):
    S=pd.concat([pd.read_csv(f"tables/seed_summary_{g}.csv") for g in "AB"])
    L=["\\begin{table}[htbp]\\centering\\small","\\caption{Five-seed robustness check on Adult (masking seeds 0--4 for the random techniques; GEN and KANON are deterministic). Entries are mean $\\pm$ SD across seeds. Fold SD within a run is at most 0.0061.}\\label{tab:seeds}",
       "\\begin{tabular}{llrcc}\\toprule","Regime & Technique & $\\theta$ & Weighted F1 & Linkage risk\\\\\\midrule"]
    for r in S.itertuples():
        L.append(f"{r.regime} & {r.technique} & {r.theta:.2f} & {r.f1_mean:.3f} $\\pm$ {r.f1_sd:.3f} & {r.risk_mean:.3f} $\\pm$ {r.risk_sd:.3f}\\\\")
    L+=["\\bottomrule\\end{tabular}\\end{table}"]
    open("tables/latex/seeds.tex","w").write("\n".join(L)+"\n")
# reference scores (written by reference_scores.py)
if os.path.exists("results/reference_scores.csv"):
    R=pd.read_csv("results/reference_scores.csv").set_index("dataset")
    ex={k:pd.read_csv(f).query("technique=='EXACT'").iloc[0] for k,f in [("adult_A","results/adult_sweep.csv"),("adult_B","results/adult_r2_sweep.csv"),("heart","results/heart_sweep.csv")]}
    twb=pd.read_csv("results/twitter_sweep.csv").query("arm=='NONE'").f1.mean()
    L=["\\begin{table}[htbp]\\centering\\small","\\caption{Reference weighted-F1 scores (fold SD in parentheses).}\\label{tab:ref}",
       "\\begin{tabular}{lcccc}\\toprule","Data & Unmasked & QIs removed & Majority floor & Unmasked risk\\\\\\midrule"]
    for k,lab in [("adult_A","Adult, regime A"),("adult_B","Adult, regime B"),("heart","Heart disease")]:
        L.append(f"{lab} & {ex[k].f1:.3f} & {R.loc[k,'qis_removed_f1']:.3f} ({R.loc[k,'qis_removed_sd']:.3f}) & {R.loc[k,'majority_f1']:.3f} & {ex[k].risk:.3f}\\\\")
    L.append(f"Twitter (text) & {twb:.3f} & \\textemdash & {R.loc['twitter','majority_f1']:.3f} & \\textemdash\\\\\\bottomrule")
    L+=["\\end{tabular}\\end{table}"]
    open("tables/latex/reference.tex","w").write("\n".join(L)+"\n")
print(c.to_string(index=False)); print(p.pivot_table(index=["dataset","Rmax"],columns="technique",values="best_f1").round(3).to_string())
print("versions: py",platform.python_version(),"numpy",numpy.__version__,"pandas",pandas.__version__,"sklearn",sklearn.__version__,"scipy",scipy.__version__,"mpl",matplotlib.__version__)

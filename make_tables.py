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
   "\\begin{tabular}{r|cccc|ccc}\\toprule","& \\multicolumn{4}{c|}{Weighted F1} & \\multicolumn{3}{c}{Identifier exposure}\\\\","$\\theta$ & ALL-RCR & RND-MATCH & PII-RCR & PII-GEN & ALL-RCR & PII-RCR & PII-GEN\\\\\\midrule"]
for th in GRID:
    row=[f"{th:.2f}"]
    for m,arms in (("f1",A),("exposure",AE)):
        for a in arms:
            v=t[(t.arm==a)&np.isclose(t.theta,th)][m].values; row.append(f3(v[0]))
    L.append(" & ".join(row)+"\\\\")
L+=["\\midrule",f"\\multicolumn{{8}}{{l}}{{Unmasked text: F1 = {base.f1:.3f} (fold SD {base.f1_sd:.3f}), exposure = 1.}}\\\\","\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/twitter.tex","w").write("\n".join(L))
# change-point
c=pd.read_csv("tables/changepoint.csv")
nm={"adult_r1":"Adult A","adult_r2":"Adult B","heart":"Heart","twitter":"Twitter"}
L=["\\begin{table}[htbp]\\centering\\small","\\caption{Change-point analysis of utility curves. sup-$F$: maximum $F$ over knots in $[0.20,0.80]$ for a continuous one-knot piecewise-linear model against a linear model; $p$ from a Monte-Carlo null distribution of the sup-$F$ statistic. Drop = largest decrease in F1 over any $0.10$ interval of $\\theta$.}\\label{tab:cp}",
   "\\begin{tabular}{llrrrrrr}\\toprule","Data & Curve & sup-$F$ & $p_{MC}$ & knot & slope before & slope after & max drop\\\\\\midrule"]
for _,r in c.iterrows():
    L.append(f"{nm[r.dataset]} & {r.technique.replace('_','-')} & {r.supF:.1f} & {r.p_MC:.3f} & {r.knot:.2f} & {r.slope_before:.2f} & {r.slope_after:.2f} & {r.max_drop_per_0p10:.3f}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/changepoint.tex","w").write("\n".join(L))
# pareto
p=pd.read_csv("tables/pareto.csv")
L=["\\begin{table}[htbp]\\centering\\small","\\caption{Best weighted F1 achievable at linkage risk $\\le R_{\\max}$ (maximum over the 19 grid levels of each technique). `--' = no grid level reaches that risk.}\\label{tab:pareto}",
   "\\begin{tabular}{llrrrrr}\\toprule","Data & $R_{\\max}$ & GEN & KANON & PERT & RCR & Unmasked\\\\\\midrule"]
for (ds,rm),g in p.groupby(["dataset","Rmax"],sort=False):
    v={r.technique:r.best_f1 for r in g.itertuples()}
    L.append(f"{nm[ds]} & {rm:.2f} & "+" & ".join(f3(v.get(t,np.nan)) for t in ["GEN","KANON","PERT","RCR"])+f" & {g.baseline.iloc[0]:.3f}\\\\")
L+=["\\bottomrule\\end{tabular}\\end{table}"]
open("tables/latex/pareto.tex","w").write("\n".join(L))
print(c.to_string(index=False)); print(p.pivot_table(index=["dataset","Rmax"],columns="technique",values="best_f1").round(3).to_string())
print("versions: py",platform.python_version(),"numpy",numpy.__version__,"pandas",pandas.__version__,"sklearn",sklearn.__version__,"scipy",scipy.__version__,"mpl",matplotlib.__version__)

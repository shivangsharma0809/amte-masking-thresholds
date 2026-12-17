"""Five-seed robustness check on Adult (reproduces thesis Table 5.8 and the numbers in Section 5.7)."""
import pandas as pd, numpy as np
for nm,f in [("A","adult_sweep_5seeds"),("B","adult_r2_sweep_5seeds")]:
    d=pd.read_csv(f"results/{f}.csv"); d=d[d.technique!="EXACT"]
    print(f"\n=== Regime {nm} ===")
    sd=d[d.technique.isin(["RCR","PERT"])].groupby(["technique","theta"])[["f1","risk"]].std()
    print("max seed SD  F1: %.4f   risk: %.4f"%(sd.f1.max(),sd.risk.max()))
    m=d.groupby(["technique","theta"])[["f1","risk"]].mean()
    print("lowest mean F1 per technique:",{t:round(m.loc[t].f1.min(),3) for t in ["GEN","KANON","PERT","RCR"]})
    p=d[(d.technique=="PERT")&np.isclose(d.theta,0.95)].sort_values("seed")
    print("PERT risk at theta=0.95 per seed:",p.risk.round(3).tolist(),"mean %.3f"%p.risk.mean())
    for R in (0.10,0.05):
        r={}
        for t in ["GEN","KANON","PERT","RCR"]:
            s=m.loc[t]; ok=s[s.risk<=R]; r[t]=round(ok.f1.max(),3) if len(ok) else None
        print(f"best mean F1 at risk <= {R}:",r)
    rows=[]
    for t in ["RCR","PERT"]:
        for th in (0.20,0.50,0.80,0.95):
            s=d[(d.technique==t)&np.isclose(d.theta,th)]
            rows.append(dict(regime=nm,technique=t,theta=th,f1_mean=s.f1.mean(),f1_sd=s.f1.std(),risk_mean=s.risk.mean(),risk_sd=s.risk.std()))
    pd.DataFrame(rows).to_csv(f"tables/seed_summary_{nm}.csv",index=False)

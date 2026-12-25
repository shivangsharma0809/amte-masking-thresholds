"""Which attributes cause the late F1 drop of GEN in Adult regime B (theta = 0.85 to 0.95)?

Starts from the GEN release at theta = 0.85 and gives one group of QIs at a time its theta = 0.95 coding (coarser bins or
fewer categories), then measures the same cross-validated weighted F1 as amte.py. The release at 0.95 is the last row.
Writes results/gen_cliff_ablation.csv.   Run (about 5 minutes):   python gen_cliff_ablation.py"""
import os, numpy as np, pandas as pd, amte
from rule_aware_attack import load

GROUPS = [("none (release at 0.85)", []), ("capital gain", ["capital-gain"]), ("age, hours per week", ["age", "hours-per-week"]),
          ("education, occupation", ["education", "occupation"]), ("marital status, relationship, work class", ["marital-status", "relationship", "workclass"]),
          ("sex, race, native country", ["sex", "race", "native-country"]), ("all (release at 0.95)", None)]


def mixed(D, group, lo=0.85, hi=0.95):
    a, _ = amte.gen(D, lo); b, _ = amte.gen(D, hi); group = D.qi_num + D.qi_cat if group is None else group
    pick = np.array([c in group for c in D.qi_num])
    return amte.Release(np.where(pick, b.mid, a.mid), np.where(pick, b.hw, a.hw), [b.fcat[i] if c in group else a.fcat[i] for i, c in enumerate(D.qi_cat)])


if __name__ == "__main__":
    D = [d for name, d, _ in load() if name == "Adult B"][0]; rows = []
    for name, group in GROUPS:
        f1, sd = amte.cv_f1(D, mixed(D, group)); rows.append(dict(coded_as_at_095=name, f1=f1, f1_sd=sd, change=f1 - (rows[0]["f1"] if rows else f1)))
        print(f"{name:45s} F1 {f1:.4f}  change {rows[-1]['change']:+.4f}", flush=True)
    os.makedirs("results", exist_ok=True); pd.DataFrame(rows).to_csv("results/gen_cliff_ablation.csv", index=False)

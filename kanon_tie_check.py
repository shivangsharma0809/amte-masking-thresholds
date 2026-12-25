"""How much do the k-anonymity results depend on ties between attributes? (README, Notes)

Mondrian cuts the attribute with the widest normalized range. Where two attributes are equally wide, amte.mondrian follows
the order returned by np.argsort, and NumPy does not order ties in the same way on every processor: its vectorized sort for
x86-64 with AVX2 or AVX-512 is not stable. The stored results were made on such a processor. This script repeats all levels
with a stable sort (the first attribute wins a tie), which gives the same groups on every processor, and compares F1 and
both risks with the stored values.

Writes results/kanon_tie_check.csv (about 15 minutes):   python kanon_tie_check.py"""
import numpy as np, pandas as pd, amte
from rule_aware_attack import load, targets, attack_group


def mondrian_stable(D, theta):
    fast = np.argsort
    np.argsort = lambda a, axis=-1, kind="stable", **kw: fast(a, axis=axis, kind=kind, **kw)
    try:
        return amte.mondrian(D, theta)
    finally:
        np.argsort = fast


if __name__ == "__main__":
    old = pd.read_csv("results/rule_aware_attack.csv").query("technique == 'KANON'").set_index(["data", "theta"]); rows = []
    for name, D, _ in load():
        t = targets(D)
        for th in amte.GRID:
            R, info = mondrian_stable(D, th); f1, sd = amte.cv_f1(D, R); s = old.loc[(name, th)]
            rows.append(dict(data=name, theta=th, k=info["k"], n_classes=info["n_classes"], f1=f1, f1_sd=sd, f1_stored=s.f1,
                             risk_eq1=amte.linkage_risk(D, R), risk_eq1_stored=s.risk_eq1,
                             risk_rule_aware=attack_group(D, R, th, t), risk_rule_aware_stored=s.risk_rule_aware))
        print(name, "done", flush=True)
    a = pd.DataFrame(rows); a.to_csv("results/kanon_tie_check.csv", index=False)
    d = pd.DataFrame({"F1": a.f1 - a.f1_stored, "risk Eq. (1)": a.risk_eq1 - a.risk_eq1_stored,
                      "risk rule-aware": a.risk_rule_aware - a.risk_rule_aware_stored}).abs().groupby(a.data)
    print("largest absolute difference from the stored values"); print(d.max().round(4).to_string())
    print("mean absolute difference"); print(d.mean().round(4).to_string())

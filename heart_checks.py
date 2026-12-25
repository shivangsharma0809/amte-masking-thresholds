"""Checks behind the paper's description of the heart-disease file (Sect. 4.1).

1. Effect of the reversed label and of the missing-value codes (ca = 4, thal = 0) on the unmasked weighted F1.
2. Optional: record-by-record comparison with UCI's processed.cleveland.data (https://doi.org/10.24432/C52P4X):
       python heart_checks.py processed.cleveland.data
Writes results/heart_checks.csv."""
import os, sys, numpy as np, pandas as pd, amte

QN, QC = ["age", "trestbps", "chol"], ["sex"]
h = pd.read_csv("data/heart.csv"); print("rows", len(h), "| unique", len(h.drop_duplicates()))
h = h.drop_duplicates().reset_index(drop=True); bad = (h.ca == 4) | (h.thal == 0)
print("target counts", h.target.value_counts().to_dict(), "| ca = 4:", int((h.ca == 4).sum()), "| thal = 0:", int((h.thal == 0).sum()))


def f1(d, y):
    D = amte.Data(d, y, QN, QC, [c for c in d.columns if c not in QN + QC + ["target"]]); return amte.cv_f1(D, amte.exact(D))


rows = []
for name, d, y in (("as distributed (used in the paper)", h, h.target), ("UCI label direction (1 = disease)", h, 1 - h.target),
                   ("rows with ca = 4 or thal = 0 dropped", h[~bad].reset_index(drop=True), h[~bad].reset_index(drop=True).target)):
    m, sd = f1(d, y); rows.append(dict(version=name, n=len(d), f1=m, f1_sd=sd)); print(f"{name:40s} n = {len(d)}  F1 {m:.4f} (fold SD {sd:.4f})")
os.makedirs("results", exist_ok=True); pd.DataFrame(rows).to_csv("results/heart_checks.csv", index=False)

if len(sys.argv) > 1:
    names = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
    u = pd.read_csv(sys.argv[1], header=None, names=names, na_values="?")
    key = ["age","sex","trestbps","chol","fbs","thalach","exang","oldpeak"]
    k = lambda d: d[key].astype(float).round(2).apply(tuple, axis=1)
    u["key"], h["key"] = k(u), k(h); print("\nUCI rows", len(u), "| keys unique:", u.key.is_unique and h.key.is_unique)
    j = h.merge(u, on="key", suffixes=("", "_uci")); print("records matched:", len(j), "of", len(h))
    print("label reversed in", int(((j.num > 0) != (j.target == 1)).sum()), "of", len(j))
    print("ca = 4 where UCI is missing:", int(((j.ca == 4) & j.ca_uci.isna()).sum()), "| UCI ca missing:", int(j.ca_uci.isna().sum()))
    print("thal = 0 where UCI is missing:", int(((j.thal == 0) & j.thal_uci.isna()).sum()), "| UCI thal missing:", int(j.thal_uci.isna().sum()))
    print("UCI patients absent from the file:", u[~u.key.isin(h.key)][names].to_dict("records"))

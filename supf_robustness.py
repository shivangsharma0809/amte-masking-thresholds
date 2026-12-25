"""Robustness check for the sup-F knee test (paper Sect. 3.3 and Table 2).
Replaces the homoskedastic Monte-Carlo null with a per-curve heteroskedastic null in
which the noise at each intensity level has standard deviation proportional to the
saved fold SD at that level (column f1_sd, averaged over seeds). sup-F is invariant to
the overall noise scale, so only the pattern of fold SDs across levels matters.
Writes tables/supf_robustness.csv."""
import numpy as np, pandas as pd
from amte import GRID
x = np.array(GRID); KN = [i for i, v in enumerate(x) if 0.20 - 1e-9 <= v <= 0.80 + 1e-9]
def rss(X, y): be = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ be; return r @ r
X0 = np.column_stack([np.ones_like(x), x])
XK = [np.column_stack([np.ones_like(x), x, np.maximum(x - x[b], 0)]) for b in KN]
def supF(y):
    r0 = rss(X0, y); n = len(y)
    return max((r0 - rss(Xb, y)) / (rss(Xb, y) / (n - 3)) for Xb in XK)
curves = {"Adult A": "results/adult_sweep.csv", "Adult B": "results/adult_r2_sweep.csv", "Heart": "results/heart_sweep.csv"}
rng = np.random.default_rng(11); NSIM = 5000; rows = []
for name, f in curves.items():
    d = pd.read_csv(f); d = d[d.technique != "EXACT"]
    for t, g in d.groupby("technique"):
        m = g.groupby("theta")[["f1", "f1_sd"]].mean().reindex(x)
        y, sd = m.f1.values, m.f1_sd.values
        F = supF(y)
        null = np.array([supF(rng.normal(0, sd)) for _ in range(NSIM)])
        rows.append(dict(data=name, technique=t, supF=round(F, 1), p_hetero=(null >= F).mean(), crit_hetero=round(np.quantile(null, 0.95), 2)))
out = pd.DataFrame(rows); out.to_csv("tables/supf_robustness.csv", index=False); print(out.to_string(index=False))

"""Sensitivity of the sup-F knee test to the knot search window.
Repeats the analysis of analysis.py with knots in [0.10, 0.90] instead of [0.20, 0.80]
and writes tables/knee_window.csv."""
import numpy as np, pandas as pd
from amte import GRID
x = np.array(GRID)
def run(lo, hi, nsim=20000, seed=7):
    BP = [i for i, v in enumerate(x) if lo - 1e-9 <= v <= hi + 1e-9]
    def lin(y):
        X = np.column_stack([np.ones_like(x), x]); r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; return r @ r
    def supF(y):
        r0 = lin(y); best = (-1, None, None)
        for b in BP:
            X = np.column_stack([np.ones_like(x), x, np.maximum(x - x[b], 0)])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ beta; r1 = r @ r
            F = (r0 - r1) / (r1 / (len(x) - 3))
            if F > best[0]: best = (F, b, beta)
        return best
    rng = np.random.default_rng(seed)
    null = np.array([supF(0.5 - 0.3 * x + rng.normal(0, 1, len(x)))[0] for _ in range(nsim)])
    crit = np.quantile(null, 0.95); rows = []
    for nm, f in [("adult_r1", "results/adult_sweep.csv"), ("adult_r2", "results/adult_r2_sweep.csv"), ("heart", "results/heart_sweep.csv")]:
        d = pd.read_csv(f); d = d[d.technique != "EXACT"]
        g = d.groupby(["technique", "theta"]).f1.mean().unstack(0)
        for t in g.columns:
            F, b, beta = supF(g[t].values.astype(float))
            rows.append(dict(window=f"{lo:.2f}-{hi:.2f}", crit=round(crit, 2), dataset=nm, technique=t, supF=round(F, 1),
                             p_MC=round((null >= F).mean(), 4), knot=x[b], slope_before=round(beta[1], 3),
                             slope_after=round(beta[1] + beta[2], 3)))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    S = pd.concat([run(0.20, 0.80), run(0.10, 0.90)], ignore_index=True)
    S.to_csv("tables/knee_window.csv", index=False); print(S.to_string(index=False))

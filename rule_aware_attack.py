"""Linkage risk against an attacker who knows the masking rule and theta (R* in the paper, Sects. 3.2 and 5.2).

The attack of Eq. (1) treats all releases alike: one point per categorical mismatch plus a scaled numeric distance.
Here the attacker scores every released record z_j by the likelihood ratio for the target's true values x_i
(attributes treated as independent, as in Fellegi-Sunter record linkage)
    s(i, j) = sum_a [ log P(z_ja | x_ia) - log f_a(z_ja) ],
picks the record with the highest score and splits ties, as in amte.linkage_risk. P is the masking rule:

  RCR    P(z = x) = 1 - theta + theta/K and P(z = v) = theta/K for every other of the K values of the column;
         f_a = relative frequency in the released column.
  PERT   Laplace density of scale theta*sigma around x for numeric QIs, exact match for categorical QIs (they are not
         masked); f_a = density of the released column, calculated exactly from the original column and the noise
         (an attacker would estimate it, and sigma, from the release).
  GEN, KANON   The rule is deterministic, so all records of the target's own group are equally likely: 1/(group size).

Masked tables and targets are those of the sweeps (same random streams), so F1 and the Eq. (1) risk are read from the
stored result files. eps_record (RCR only) = sum_a log(1 + K_a (1 - theta)/theta) is the local-differential-privacy
budget of one record in one release. It holds if the K values of every column are public and the seed is secret.

Run after the five-seed sweeps (about 10 minutes):   python rule_aware_attack.py [--seeds 5]
Writes results/rule_aware_attack.csv and tables/equal_risk.csv (Table 3 of the paper)."""
import argparse, os, numpy as np, pandas as pd, amte

ADULT = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship",
         "race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
TECHS = ["GEN", "KANON", "PERT", "RCR"]


def load():
    """The three tabular settings of the paper: (name, amte.Data, stored sweep with all masking seeds)."""
    df = pd.read_csv("data/adult-all.csv", header=None, names=ADULT, skipinitialspace=True)
    y = (df.income == ">50K").astype(int); cat = ["sex","race","education","occupation","native-country"]; out = []
    for name, qn, qc, f in (("Adult A", ["age","hours-per-week"], cat, "adult_sweep_5seeds"),
                            ("Adult B", ["age","hours-per-week","capital-gain"], cat + ["marital-status","relationship","workclass"], "adult_r2_sweep_5seeds")):
        out.append((name, amte.Data(df, y, qn, qc, [c for c in df.columns if c not in qn + qc + ["income", "education-num"]]), f))
    h = pd.read_csv("data/heart.csv").drop_duplicates().reset_index(drop=True); qn, qc = ["age","trestbps","chol"], ["sex"]
    out.append(("Heart", amte.Data(h, h.target, qn, qc, [c for c in h.columns if c not in qn + qc + ["target"]]), "heart_sweep"))
    return out


def targets(D, m=1000):
    return np.random.default_rng(0).choice(D.n, min(m, D.n), replace=False)                # as in amte.linkage_risk


def success(S, tt):
    """Expected success for a block of targets tt from the score matrix S (records x targets), ties split evenly."""
    tie = S >= S.max(0) - 1e-9
    return np.sum(tie[tt, np.arange(len(tt))] / tie.sum(0))


def attack_rcr(D, R, theta, t, chunk=40):
    base = np.zeros(D.n); cols = []
    for j in range(D.num.shape[1]):
        u = np.unique(D.num[:, j]); cols.append((np.searchsorted(u, D.num[:, j]), np.searchsorted(u, R.mid[:, j]), len(u)))
    for c, K in enumerate(D.K):
        cols.append((D.codes[:, c], R.fcat[c].argmax(1), K))
    for x, z, K in cols:
        base += np.log(theta / K) - np.log(np.bincount(z, minlength=K)[z] / D.n)
    total = 0.0
    for s in range(0, len(t), chunk):
        tt = t[s:s + chunk]; S = np.repeat(base[:, None], len(tt), 1)
        for x, z, K in cols:
            S += np.log(1 + K * (1 - theta) / theta) * (z[:, None] == x[tt][None, :])      # log of P(match)/P(mismatch)
        total += success(S, tt)
    return total / len(t)


def attack_pert(D, R, theta, t, chunk=40):
    b = theta * D.num.std(axis=0); base = np.zeros(D.n)
    for j in range(D.num.shape[1]):
        v, n = np.unique(D.num[:, j], return_counts=True); z = R.mid[:, j]; f = np.zeros(D.n)
        for s in range(0, D.n, 5000):
            f[s:s + 5000] = np.exp(-np.abs(z[s:s + 5000, None] - v[None, :]) / b[j]) @ (n / D.n)
        base -= np.log(f)                                                                  # 1/(2b) cancels in the ratio
    key = np.unique(D.codes, axis=0, return_inverse=True)[1].ravel()                       # categorical QIs stay exact
    total = 0.0
    for s in range(0, len(t), chunk):
        tt = t[s:s + chunk]; S = np.repeat(base[:, None], len(tt), 1)
        for j in range(D.num.shape[1]):
            S -= np.abs(R.mid[:, j][:, None] - D.num[tt, j][None, :]) / b[j]
        S[key[:, None] != key[tt][None, :]] = -np.inf
        total += success(S, tt)
    return total / len(t)


def attack_group(D, R, theta, t):
    """GEN and KANON: records with the same released QI cells form the target's group."""
    cells = np.hstack([R.mid, R.hw] + [f > 0 for f in R.fcat])
    _, g, n = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return float(np.mean(1.0 / n[g.ravel()[t]]))


ATTACK = {"RCR": attack_rcr, "PERT": attack_pert, "GEN": attack_group, "KANON": attack_group}


def equal_risk(a):
    """Table 3: best weighted F1 at risk <= Rmax under both attacks. Adult: masking seed 0; heart: means over the seeds."""
    rows = []
    for data in ("Adult A", "Adult B", "Heart"):
        d = a[a.data == data]; d = d[d.seed == 0] if data != "Heart" else d
        g = d.groupby(["technique", "theta"])[["f1", "risk_eq1", "risk_rule_aware"]].mean()
        for rm in (0.20, 0.10, 0.05):
            r = dict(data=data, Rmax=rm)
            for t in TECHS:
                for col, mark in (("risk_eq1", ""), ("risk_rule_aware", "*")):
                    ok = g.loc[t][g.loc[t][col] <= rm]; r[t + mark] = round(ok.f1.max(), 3) if len(ok) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); n_seeds = ap.parse_args().seeds
    rows = []
    for name, D, f in load():
        old = pd.read_csv(f"results/{f}.csv").set_index(["technique", "theta", "seed"]); t = targets(D)
        for tech in TECHS:
            for seed in range(n_seeds if tech in amte.STOCHASTIC else 1):
                for th in amte.GRID:
                    R, _ = amte.TECH[tech](D, th, np.random.default_rng(1000 * seed + int(th * 100)))   # as in amte.run_sweep
                    eps = round(sum(np.log(1 + K * (1 - th) / th) for K in [len(np.unique(c)) for c in D.num.T] + D.K), 2) if tech == "RCR" else np.nan
                    rows.append(dict(data=name, technique=tech, theta=th, seed=seed, f1=old.f1[(tech, th, seed)],
                                     risk_eq1=old.risk[(tech, th, seed)], risk_rule_aware=ATTACK[tech](D, R, th, t), eps_record=eps))
            print(name, tech, "done", flush=True)
    a = pd.DataFrame(rows); os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
    a.to_csv("results/rule_aware_attack.csv", index=False)
    e = equal_risk(a); e.to_csv("tables/equal_risk.csv", index=False)
    print("\nLinkage risk under both attacks (mean over seeds)")
    print(a.groupby(["data", "technique", "theta"])[["f1", "risk_eq1", "risk_rule_aware"]].mean().round(3).unstack(1).to_string())
    print("\nBest weighted F1 at risk <= Rmax; * = attacker knows the masking rule"); print(e.to_string(index=False))

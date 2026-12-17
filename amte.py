"""AMTE (rebuilt): masking sweep, linkage-attack privacy metric, CV utility.

Design (documented in thesis Chapter 3/4):
  * The data owner masks the quasi-identifiers (QIs) of the whole dataset (labels never used),
    then the analyst runs stratified 5-fold CV on the masked release.
  * Every technique outputs the same *release representation*:
      numeric QI  -> (midpoint, half-width)       exact value: hw=0
      categorical -> set of compatible categories exact value: singleton
  * Utility  U = weighted F1 (5-fold stratified CV, Random Forest, n_estimators=100, rs=42).
  * Privacy  R = expected linkage success of a nearest-neighbour adversary who knows the
                 target's true QIs (lower = more private). Valid for all four techniques.
"""
import numpy as np, pandas as pd, time, os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

GRID = [round(0.05 * i, 2) for i in range(1, 20)]          # 0.05 ... 0.95
KMAX = 50                                                    # KANON: k = max(2, round(KMAX*theta))


class Data:
    def __init__(self, df, y, qi_num, qi_cat, nonqi_cols):
        self.n = len(df)
        self.y = np.asarray(y)
        self.qi_num, self.qi_cat = qi_num, qi_cat
        self.num = df[qi_num].to_numpy(float)
        self.num_range = np.ptp(self.num, axis=0)
        self.levels = []
        for c in qi_cat:                                     # frequency-ordered levels
            vc = df[c].value_counts()
            lv = sorted(vc.index, key=lambda v: (-vc[v], str(v)))
            self.levels.append(lv)
        self.codes = np.column_stack([pd.Categorical(df[c], categories=lv).codes
                                      for c, lv in zip(qi_cat, self.levels)]).astype(int)
        self.K = [len(lv) for lv in self.levels]
        self.nonqi = pd.get_dummies(df[nonqi_cols]).to_numpy(np.float32)


class Release:
    def __init__(self, mid, hw, fcat):
        self.mid, self.hw, self.fcat = mid, hw, fcat         # fcat: list of (n x K) row-normalised float32
        self.member = [f > 0 for f in fcat]


def _onehot(codes, K):
    M = np.zeros((len(codes), K), np.float32)
    M[np.arange(len(codes)), codes] = 1.0
    return M


def exact(D):
    return Release(D.num.copy(), np.zeros_like(D.num), [_onehot(D.codes[:, c], D.K[c]) for c in range(len(D.K))])


def rcr(D, theta, rng):
    mid = D.num.copy()
    for j in range(mid.shape[1]):
        m = rng.random(D.n) < theta
        mid[m, j] = rng.choice(np.unique(D.num[:, j]), m.sum())
    f = []
    for c in range(len(D.K)):
        codes = D.codes[:, c].copy()
        m = rng.random(D.n) < theta
        codes[m] = rng.integers(0, D.K[c], m.sum())
        f.append(_onehot(codes, D.K[c]))
    return Release(mid, np.zeros_like(mid), f), {}


def gen(D, theta, rng=None):
    mid = np.zeros_like(D.num); hw = np.zeros_like(D.num); nbs = []
    for j in range(D.num.shape[1]):
        x = D.num[:, j]; nb0 = len(np.unique(x))
        nb = max(2, int(np.floor((1 - theta) * nb0))); nbs.append(nb)
        edges = np.linspace(x.min(), x.max(), nb + 1)
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, nb - 1)
        mid[:, j] = (edges[idx] + edges[idx + 1]) / 2
        hw[:, j] = (edges[idx + 1] - edges[idx]) / 2
    f = []
    for c in range(len(D.K)):
        K = D.K[c]; m = max(1, int(np.ceil((1 - theta) * K)))
        codes = D.codes[:, c]
        M = np.zeros((D.n, K), np.float32)
        keep = codes < m
        M[np.nonzero(keep)[0], codes[keep]] = 1.0
        if m < K:
            M[~keep, m:] = 1.0 / (K - m)                      # merged "OTHER" group
        f.append(M)
    return Release(mid, hw, f), {"nbins": nbs}


def pert(D, theta, rng):
    sd = D.num.std(axis=0)
    mid = D.num + rng.laplace(0.0, theta * sd, D.num.shape)
    return Release(mid, np.zeros_like(mid), exact(D).fcat), {}


def mondrian(D, theta, rng=None):
    k = max(2, int(round(KMAX * theta)))
    X = np.hstack([D.num, D.codes.astype(float)])
    gw = np.ptp(X, axis=0); gw[gw == 0] = 1
    stack, parts = [np.arange(D.n)], []
    while stack:
        idx = stack.pop()
        if len(idx) < 2 * k:
            parts.append(idx); continue
        sub = X[idx]
        widths = np.ptp(sub, axis=0) / gw
        done = False
        for j in np.argsort(-widths):
            if widths[j] == 0:
                break
            v = sub[:, j]; o = np.argsort(v, kind="stable"); vs = v[o]
            ch = np.nonzero(vs[1:] != vs[:-1])[0] + 1
            ok = ch[(ch >= k) & (len(idx) - ch >= k)]
            if len(ok) == 0:
                continue
            b = ok[np.argmin(np.abs(ok - len(idx) // 2))]
            stack.append(idx[o[:b]]); stack.append(idx[o[b:]]); done = True; break
        if not done:
            parts.append(idx)
    mid = np.zeros_like(D.num); hw = np.zeros_like(D.num)
    f = [np.zeros((D.n, K), np.float32) for K in D.K]
    for idx in parts:
        lo = D.num[idx].min(0); hi = D.num[idx].max(0)
        mid[idx] = (lo + hi) / 2; hw[idx] = (hi - lo) / 2
        for c in range(len(D.K)):
            u = np.unique(D.codes[idx, c])
            f[c][np.ix_(idx, u)] = 1.0 / len(u)
    sizes = np.array([len(p) for p in parts])
    return Release(mid, hw, f), {"k": k, "min_class": int(sizes.min()), "n_classes": len(parts)}


TECH = {"RCR": rcr, "GEN": gen, "PERT": pert, "KANON": mondrian}
STOCHASTIC = {"RCR", "PERT"}


def linkage_risk(D, R, m=1000, chunk=250, seed=0):
    """Expected success of a nearest-neighbour linkage adversary (knows target's true QIs)."""
    rng = np.random.default_rng(seed)
    m = min(m, D.n); chunk = min(chunk, m)
    targets = rng.choice(D.n, m, replace=False)
    total = 0.0
    for s in range(0, m, chunk):
        t = targets[s:s + chunk]
        d = np.zeros((D.n, len(t)), np.float32)
        for c in range(len(D.K)):
            d += (~R.member[c][:, D.codes[t, c]]).astype(np.float32)
        for j in range(D.num.shape[1]):
            gap = np.abs(D.num[t, j][None, :] - R.mid[:, j][:, None]) - R.hw[:, j][:, None]
            d += np.maximum(gap, 0).astype(np.float32) / D.num_range[j]
        mn = d.min(axis=0)
        tie = d <= mn[None, :] + 1e-5
        true_in = tie[t, np.arange(len(t))]
        total += np.sum(true_in / tie.sum(axis=0))
    return total / m


def cv_f1(D, R, n_estimators=100):
    X = np.hstack([R.mid.astype(np.float32)] + R.fcat + [D.nonqi])
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    sc = []
    for tr, te in skf.split(X, D.y):
        rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        rf.fit(X[tr], D.y[tr])
        sc.append(f1_score(D.y[te], rf.predict(X[te]), average="weighted"))
    return float(np.mean(sc)), float(np.std(sc, ddof=1))


def run_sweep(name, D, out_csv, budget_s=250, seeds=(0, 1), techs=("GEN", "KANON", "RCR", "PERT"), n_estimators=100):
    t0 = time.time()
    done = set()
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        done = set(zip(old.technique, old.theta, old.seed))
    tasks = [("EXACT", 0.0, 0)]
    for si, seed in enumerate(seeds):
        for th in GRID:
            for t in techs:
                if si > 0 and t not in STOCHASTIC:
                    continue
                tasks.append((t, th, seed))
    rows, left = [], 0
    for (t, th, seed) in tasks:
        if (t, th, seed) in done:
            continue
        if time.time() - t0 > budget_s:
            left += 1; continue
        s = time.time(); rng = np.random.default_rng(1000 * seed + int(th * 100))
        if t == "EXACT":
            R, info = exact(D), {}
        else:
            R, info = TECH[t](D, th, rng)
        f1, sd = cv_f1(D, R, n_estimators)
        rk = linkage_risk(D, R)
        row = dict(dataset=name, technique=t, theta=th, seed=seed, f1=f1, f1_sd=sd, risk=rk,
                   k=info.get("k"), min_class=info.get("min_class"), secs=round(time.time() - s, 1))
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        print(t, th, seed, round(f1, 4), round(rk, 4), info.get("k"), info.get("min_class"), row["secs"], flush=True)
    return left

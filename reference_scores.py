"""Reference scores for Table 1 of the paper (thesis Table 4.1): unmasked F1, F1 with all QIs removed
("trivial sanitization"), and the majority-class floor. Same model and CV as amte.py.
Writes results/reference_scores.csv. Run from the repository root after placing data/ files."""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import amte

def cv_f1(X, y):
    sc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X[tr], y[tr])
        sc.append(f1_score(y[te], rf.predict(X[te]), average="weighted"))
    return float(np.mean(sc)), float(np.std(sc, ddof=1))

def majority(y):
    y = np.asarray(y); return float(f1_score(y, np.full_like(y, np.bincount(y).argmax()), average="weighted"))

rows = []
cols = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship",
        "race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
df = pd.read_csv("data/adult-all.csv", header=None, names=cols, skipinitialspace=True)
y = (df.income == ">50K").astype(int).values
regimes = {"adult_A": (["age","hours-per-week"], ["sex","race","education","occupation","native-country"]),
           "adult_B": (["age","hours-per-week","capital-gain"],
                       ["sex","race","education","occupation","native-country","marital-status","relationship","workclass"])}
for name, (qn, qc) in regimes.items():
    non = [c for c in df.columns if c not in qn + qc + ["income", "education-num"]]
    D = amte.Data(df, y, qn, qc, non)
    f, s = cv_f1(D.nonqi, y)
    rows.append(dict(dataset=name, qis_removed_f1=f, qis_removed_sd=s, majority_f1=majority(y)))

h = pd.read_csv("data/heart.csv").drop_duplicates().reset_index(drop=True)
yh = h.target.values
qn, qc = ["age","trestbps","chol"], ["sex"]
D = amte.Data(h, yh, qn, qc, [c for c in h.columns if c not in qn + qc + ["target"]])
f, s = cv_f1(D.nonqi, yh)
rows.append(dict(dataset="heart", qis_removed_f1=f, qis_removed_sd=s, majority_f1=majority(yh)))

if os.path.exists("data/Tweets.csv"):
    yt = pd.read_csv("data/Tweets.csv").airline_sentiment.values
    vals, counts = np.unique(yt, return_counts=True)
    rows.append(dict(dataset="twitter", qis_removed_f1=np.nan, qis_removed_sd=np.nan,
                     majority_f1=float(f1_score(yt, np.full(len(yt), vals[counts.argmax()]), average="weighted"))))

os.makedirs("results", exist_ok=True)
out = pd.DataFrame(rows); out.to_csv("results/reference_scores.csv", index=False)
print(out.round(4).to_string(index=False))

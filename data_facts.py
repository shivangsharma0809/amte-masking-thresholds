"""Counts quoted in the data section of the paper (Sect. 4.1) that no other script prints.

Adult:   records with a missing entry "?", input features, share of records whose fnlwgt value occurs only once.
Twitter: tweets, repeated tweet IDs, tokens, identifier-like tokens (rule of run_twitter_lib.py), and the share of these
         that are handles of the six airlines (case-insensitive, punctuation after the handle allowed).
Writes results/data_facts.csv.   Run (about 10 seconds):   python data_facts.py"""
import os, re, pandas as pd
import run_twitter_lib as T

ADULT = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship",
         "race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
HANDLE = re.compile(r"@(virginamerica|united|southwestair|jetblue|usairways|americanair)\b", re.I)

a = pd.read_csv("data/adult-all.csv", header=None, names=ADULT, skipinitialspace=True)
inputs = a.drop(columns=["income", "education-num"]); text = [c for c in inputs if not pd.api.types.is_numeric_dtype(inputs[c])]
once = a.fnlwgt.map(a.fnlwgt.value_counts()) == 1
ids = T.t.tweet_id; words = [w for s in T.toks for w in s]; like = [w for w in words if T.isPII(w)]

rows = [("Adult", "records", len(a)),
        ("Adult", "records with at least one ?", int((a == "?").any(axis=1).sum())),
        ("Adult", "input features (education-num dropped, ? kept as a category)", inputs.shape[1] - len(text) + sum(a[c].nunique() for c in text)),
        ("Adult", "records whose fnlwgt value occurs once, percent", round(100 * once.mean(), 1)),
        ("Twitter", "tweets", len(T.t)),
        ("Twitter", "repeated tweet IDs", int(ids.duplicated().sum())),
        ("Twitter", "tokens", len(words)),
        ("Twitter", "identifier-like tokens", len(like)),
        ("Twitter", "identifier-like tokens, percent of all tokens", round(100 * len(like) / len(words), 1)),
        ("Twitter", "airline handles, percent of identifier-like tokens", round(100 * sum(bool(HANDLE.match(w)) for w in like) / len(like), 1))]
out = pd.DataFrame(rows, columns=["data", "quantity", "value"], dtype=object); print(out.to_string(index=False))
os.makedirs("results", exist_ok=True); out.to_csv("results/data_facts.csv", index=False)

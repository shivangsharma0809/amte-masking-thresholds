# AMTE: Automated Masking Threshold Explorer

Code and results for the paper **"Utility–Privacy Trade-Offs of Data Masking: Comparing Four Techniques on a Common Linkage-Risk Axis With Knee Detection"** (Shivang Sharma; JECRC University, Jaipur).

AMTE sweeps masking intensity from 5% to 95% (19 levels) across four techniques (random replacement RCR, generalization GEN, Laplace perturbation PERT, Mondrian k-anonymity KANON), measures utility (5-fold cross-validated weighted F1) and privacy (risk under a nearest-neighbor linkage attack and under a second attack that knows the masking rule), tests utility curves for knees (sup-F), and selects configurations under a risk budget.

## Files
| File | Purpose |
|---|---|
| `amte.py` | Maskers, Mondrian, linkage risk, cross-validated utility, resumable sweep |
| `run_adult.py`, `run_adult2.py` | UCI Adult regime A (QIs only) and regime B (QIs + predictive attributes) |
| `run_heart.py` | Cleveland heart-disease sweep (5 masking seeds) |
| `run_twitter.py` | Twitter airline sentiment token-masking sweep (3 seeds) |
| `run_twitter_control.py`, `run_twitter_lib.py` | Matched-count control arm RND-MATCH (same number of masked tokens as PII-RCR, chosen among non-identifier tokens) and shared helpers |
| `reference_scores.py` | Reference scores (paper Table 1, thesis Table 4.1): F1 with all QIs removed and the majority-class floor |
| `supf_robustness.py` | Robustness check of the sup-F test with a heteroskedastic null built from each level's fold SD |
| `knee_window_sensitivity.py` | Repeats the knee test with the knot window widened from [0.20, 0.80] to [0.10, 0.90] (tables/knee_window.csv) |
| `analysis.py` | Change-point test (`tables/changepoint.csv`) and risk-constrained table (`tables/pareto.csv`) |
| `paper_figures.py` | Draws Figs. 1-3 of the paper as printed, from the files in `results/` (`figures_print/`, vector PDF and PNG) |
| `paper_assets.py` | The same data in the style of the thesis (`figures/` at thesis width; `figures_paper/` at paper width, an earlier layout that the paper no longer uses) and LaTeX versions of the tables. Table 3 of the paper has one more column, RCR*, from `tables/equal_risk.csv` |
| `make_tables.py` | All thesis result tables (`tables/latex/`) |
| `seed_check.py` | Five-seed robustness check on Adult |
| `rule_aware_attack.py` | Second linkage attack for all four techniques: the attacker knows the masking rule and theta and scores records by log-likelihood ratio (R* in the paper, Sects. 3.2 and 5.2). Writes `results/rule_aware_attack.csv` (both risks for every level and seed, and the local-DP epsilon of RCR) and `tables/equal_risk.csv` (Table 3 of the paper) |
| `kanon_tie_check.py` | How much the k-anonymity results depend on ties between attributes (paper Sect. 6, and see Notes; `results/kanon_tie_check.csv`) |
| `gen_cliff_ablation.py` | Which attributes cause the late F1 drop of GEN in regime B (paper Sect. 5.1; `results/gen_cliff_ablation.csv`) |
| `heart_checks.py` | Effect of the reversed labels and missing-value codes in the heart file, and optional comparison with UCI's `processed.cleveland.data` (paper Sect. 4.1; `results/heart_checks.csv`) |
| `data_facts.py` | Counts quoted in the paper's data section (Sect. 4.1): missing entries, unique census weights, repeated tweet IDs, airline handles (`results/data_facts.csv`) |
| `results/*.csv` | Raw per-level results. `adult_sweep.csv` and `adult_r2_sweep.csv` hold masking seed 0 (used for the main tables); `*_5seeds.csv` hold seeds 0-4 for RCR and PERT (GEN and KANON draw no random numbers) |
| `tables/`, `figures/`, `figures_paper/`, `figures_print/` | Generated tables and figures for the paper and the thesis |

## Data (not included; download into a `data/` folder)
- `data/adult-all.csv`: UCI Adult (Becker & Kohavi 1996, https://doi.org/10.24432/C5XW20), 48,842 rows, no header. This merged file is not distributed by UCI (which provides `adult.data` and `adult.test`); it was taken from https://github.com/jbrownlee/Datasets, whose copy matches the checksum below.
- `data/heart.csv`: Cleveland heart disease, 303 rows (302 unique): `dataset.csv` from https://github.com/kb22/Heart-Disease-Prediction, whose notebook names https://www.kaggle.com/ronitf/heart-disease-uci as its source. In this re-encoded copy `target` = 1 means no disease (reversed relative to UCI), and missing values appear as `ca` = 4 and `thal` = 0; the scripts use the file as is.
- `data/Tweets.csv`: Twitter US Airline Sentiment (Figure Eight, formerly CrowdFlower), 14,640 tweets. https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

SHA-256 of the files used: adult-all.csv `21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2`, heart.csv `e31e52eb5ee890c1a11a3baef3df95e8174718d5b94b0a8b77665ec3c07328ff`, Tweets.csv `ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e`.

## Run
```
pip install -r requirements.txt
python run_adult.py 250                  # repeat each sweep until it prints "TASKS LEFT: 0"
python run_adult2.py 250
python run_heart.py 250
python run_twitter.py 250
python run_twitter_control.py 250
python run_adult.py 250 --five-seeds     # optional five-seed check, about 78 min
python run_adult2.py 250 --five-seeds    # optional five-seed check, about 89 min
python reference_scores.py               # reference scores (QIs removed, majority floor)
python analysis.py                       # change-point and risk-budget tables
python supf_robustness.py                # sup-F robustness check (tables/supf_robustness.csv)
python knee_window_sensitivity.py        # knot-window sensitivity (tables/knee_window.csv)
python seed_check.py                     # five-seed summary (tables/seed_summary_*.csv)
python rule_aware_attack.py              # attack that knows the masking rule, needs the five-seed sweeps, about 10 min
python gen_cliff_ablation.py             # attributes behind the GEN cliff in regime B, about 5 min
python heart_checks.py                   # label and missing-code checks on the heart file
python data_facts.py                     # counts quoted in Sect. 4.1 of the paper
python kanon_tie_check.py                # effect of ties on k-anonymity (Sect. 6 of the paper), about 15 min
python paper_figures.py                  # Figs. 1-3 of the paper (figures_print/), needs reference_scores.py and rule_aware_attack.py
python paper_assets.py                   # figures at thesis width (figures/) and LaTeX tables (cp.tex, sens.tex, pareto_paper.tex)
AMTE_FIGW=4.8 AMTE_FIGDIR=figures_paper python paper_assets.py   # the same figures at paper width (figures_paper/)
python make_tables.py                    # all thesis result tables (tables/latex/*.tex); run last
```
Each sweep script takes a time budget in seconds and resumes where it stopped (levels already in the results CSV are skipped). This repository contains the complete results, so the sweeps have nothing left to compute. To compute one again, first move its CSV file out of `results/`. Versions used: Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib 3.11.2. Recorded run time: main sweeps about 64 minutes, five-seed check about 2.8 hours more (hardware-dependent; the random forest uses all available cores).

## Notes
- The main Adult tables use masking seed 0; all levels of RCR and PERT were also run with seeds 0-4, and `seed_check.py` summarizes them (seed SD at most 0.003 in F1 and 0.018 in risk; 0.022 for the risk under the rule-aware attack).
- PERT is plain Laplace noise and gives no record-level differential privacy, because categorical QIs stay exact. RCR is k-ary randomized response: with public value sets, each cell is epsilon-locally differentially private with epsilon = ln(1 + K(1 - theta)/theta). The seeds used here are public, so these files themselves carry no guarantee.
- The Adult census weight `fnlwgt` is not treated as a quasi-identifier: it stays unmasked in both regimes, is an input of the classifier, and is ignored by both attacks (paper Sects. 3.2 and 4.1).
- Ties and processors: two steps leave the order of equal values to NumPy's default sort, and this order differs between x86-64 processors with AVX-512 (they give the stored results), those with AVX2 only, and all others. Both effects are small, but knee statistics react to them (paper Sects. 5.3 and 6).
  - k-anonymity: Mondrian cuts the attribute with the widest normalized range. Where two are equally wide, `amte.py` takes the one that `np.argsort` returns first. AVX-512 and AVX2 give the same groups. Other processors cut some groups differently: F1 changes by at most 0.0023 and risk by at most 0.0018 on Adult (0.021 and 0.020 on the heart data, where the fold SD is 0.05). In Table 2 of the paper, the sup-F values of KANON become 89.0 (Adult A), 86.1 (Adult B) and 24.3 (heart) instead of 67.7, 146.2 and 28.9; all three curves still have a knee and none has a cliff. In Table 3, every KANON entry on Adult moves by less than 0.003; on the heart data, the entry at 0.05 becomes 0.816 instead of 0.826, well within the fold SD. `kanon_tie_check.py` repeats all levels with a stable sort, which gives the same groups on every processor.
  - Text: scikit-learn keeps the 5,000 most frequent terms of each training fold, and the same kind of sort decides between terms that are equally frequent at this limit. With AVX2 only and with neither, F1 changes by at most 0.0032 in a single run and 0.0017 in the mean over the seeds. ALL-RCR keeps the largest sup-F of all 16 curves (317.8 and 287.1 instead of 320.5), and RND-MATCH still shows no knee. The two small flags are not robust: p becomes 0.12 and 0.17 instead of 0.016 for PII-RCR, and 0.029 and 0.050 instead of 0.002 for PII-GEN. To repeat this, move the two Twitter CSV files out of `results/`, set the environment variable `NPY_DISABLE_CPU_FEATURES` to `X86_V4` (AVX2 only) or `X86_V3 X86_V4` (neither), and run both Twitter sweeps and `analysis.py` again.
- The AI tool Claude (Anthropic; most recently Opus 5.6, December 2026) was used to write the code in this repository, to design the rule-aware attack, to draft and edit parts of the paper, and for formatting, consistency checks and fact verification. The author reviewed all changes and takes full responsibility for the content.

## License
MIT (see `LICENSE`).

## Output locations
`analysis.py` and the robustness scripts write CSV tables to `tables/`; `paper_figures.py` writes to `figures_print/`; `paper_assets.py` writes figures to `figures/` (or the folder in `AMTE_FIGDIR`); `make_tables.py` and `paper_assets.py` write LaTeX table fragments to `tables/latex/`. Folders are created automatically. The scripts were smoke-tested from a clean unzip.

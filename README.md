# AMTE: Automated Masking Threshold Explorer

Code and results for the paper **"Utility–Privacy Trade-Offs of Data Masking: Comparing Four Techniques on a Common Linkage-Risk Axis With Knee Detection"** (Shivang Sharma; JECRC University, Jaipur).

AMTE sweeps masking intensity from 5% to 95% (19 levels) across four techniques (random replacement RCR, generalization GEN, Laplace perturbation PERT, Mondrian k-anonymity KANON), measures utility (5-fold cross-validated weighted F1) and privacy (nearest-neighbor linkage-attack risk), tests utility curves for knees (sup-F), and selects configurations under a risk budget.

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
| `paper_assets.py` | Figures (`figures/` at thesis width; `figures_paper/` at paper width) and the paper's LaTeX tables |
| `make_tables.py` | All thesis result tables (`tables/latex/`) |
| `seed_check.py` | Five-seed robustness check on Adult |
| `results/*.csv` | Raw per-level results. `adult_sweep.csv` and `adult_r2_sweep.csv` hold masking seed 0 (used for the main tables); `*_5seeds.csv` hold seeds 0-4 for RCR and PERT (GEN and KANON are deterministic) |
| `tables/`, `figures/`, `figures_paper/` | Generated tables and figures used in the paper and the thesis |

## Data (not included; download into a `data/` folder)
- `data/adult-all.csv`: UCI Adult (Becker & Kohavi 1996, https://doi.org/10.24432/C5XW20), 48,842 rows, no header. This merged file is not distributed by UCI (which provides `adult.data` and `adult.test`); it was taken from https://github.com/jbrownlee/Datasets, whose copy matches the checksum below.
- `data/heart.csv`: Cleveland heart disease, 303 rows (302 unique): `dataset.csv` from https://github.com/kb22/Heart-Disease-Prediction. In this re-encoded copy `target` = 1 means no disease (reversed relative to UCI), and missing values appear as `ca` = 4 and `thal` = 0; the scripts use the file as is.
- `data/Tweets.csv`: Twitter US Airline Sentiment (Crowdflower), 14,640 tweets. https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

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
python paper_assets.py                   # figures at thesis width (figures/) and paper LaTeX tables (cp.tex, sens.tex, pareto_paper.tex)
AMTE_FIGW=4.8 AMTE_FIGDIR=figures_paper python paper_assets.py   # the same figures at paper width (figures_paper/)
python make_tables.py                    # all thesis result tables (tables/latex/*.tex); run last
```
Each sweep script takes a time budget in seconds and resumes where it stopped (levels already in the results CSV are skipped). Versions used: Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib 3.11.2. Recorded run time: main sweeps about 64 minutes, five-seed check about 2.8 hours more (hardware-dependent; the random forest uses all available cores).

## Notes
- The main Adult tables use masking seed 0; all levels of RCR and PERT were also run with seeds 0-4, and `seed_check.py` summarizes them (seed SD at most 0.003 in F1 and 0.018 in risk).
- PERT is plain Laplace noise and carries no differential-privacy guarantee.
- Generative AI (Claude, Anthropic) was used to write and run the experimental code, carry out the statistical analysis and draft the manuscript text. The author chose the research questions, datasets and QI sets, approved the experimental design, ran parts of the code, checked the reported numbers against the result files and the references against their sources, reviewed the interpretation and conclusions, edited the text and is fully responsible for the content. See the paper's Declarations.

## License
MIT (see `LICENSE`).

## Output locations
`analysis.py` and the robustness scripts write CSV tables to `tables/`; `paper_assets.py` writes figures to `figures/` (or the folder in `AMTE_FIGDIR`); `make_tables.py` and `paper_assets.py` write LaTeX table fragments to `tables/latex/`. Folders are created automatically. The scripts were smoke-tested from a clean unzip.

# Assignment Completion Checklist

Status legend: `[ ]` not started · `[~]` in progress · `[x]` done **and verified** (evidence noted)

## 0. Setup
- [x] Workspace inspected (was empty; no existing user files to protect)
- [x] Python 3.10.4 venv created at `.venv/` with pinned libraries (`requirements.txt`)
- [x] Local git repository. Commits and pushes are made only by the owner; the assistant has not committed or pushed anything
- [x] `.gitignore` excludes raw data, credentials (`kaggle.json`), the venv and helper scratch output
- [x] Dataset download routes verified: Telco (IBM GitHub), Adult (UCI), Groceries (GitHub mirror, identical to the Kaggle file: 38,765 rows); MD5 sums in each `data/README.md`
- [x] Kaggle API route and manual upload implemented as options (no Kaggle credentials on this machine, so the public route is the one actually exercised)

## Per-project deliverables

| Deliverable | 01 CRISP-DM | 02 SEMMA | 03 KDD | Evidence |
|---|---|---|---|---|
| Source module (`src/`) | [x] | [x] | [x] | `src/*.py`, embedded verbatim in each notebook |
| Colab-compatible notebook, executed top to bottom | [x] | [x] | [x] | `reports/verification_log.md` §1: ERRORS 0 (all three) |
| Every phase: purpose, subtasks, actions, rationale, code, results, figures, problems, completion criteria, limitations | [x] | [x] | [x] | Notebook phase sections; reviewed in both review cycles |
| Kaggle API + manual upload + public URL data instructions | [x] | [x] | [x] | `data/README.md`; `DATA_SOURCE` switch in each notebook |
| Tests (`pytest`) passing | [x] 37 | [x] 41 | [x] 21 | Verification logs §2 |
| Saved model / artifacts reload verified | [x] | [x] | [x] | Reload assertions in the notebooks; artifact tests |
| Deployment interface working (Streamlit, local) | [x] | [x] | [x] | AppTest + live health check (server stopped afterwards) + `figures/app_screenshot.png` |
| Batch scoring CLI | [x] | [x] | n/a | Verification logs §3 (a rule explorer has nothing to batch-score) |
| Figures saved to `figures/` | [x] | [x] | [x] | |
| Critique log: review cycle 1 | [x] | [x] | [x] | `critique_log.md` |
| Critique log: corrections implemented | [x] | [x] | [x] | |
| Critique log: review cycle 2 | [x] | [x] | [x] | |
| Academic methodology report | [x] | [x] | [x] | `reports/methodology_report.md` |
| Project README | [x] | [x] | [x] | |
| Medium article (draft, not published) | [x] | [x] | [x] | `reports/medium_article.md` |
| Code & artifact walkthrough | [x] | [x] | [x] | `reports/walkthrough.md` |
| Demo video script + recording checklist | [x] | [x] | [x] | `reports/demo_video_script.md` (local; excluded from git by the owner's `.gitignore` rule) |
| Deployment documentation | [x] | [x] | [x] | `reports/deployment.md` (no public deployment claimed) |

## Project-specific requirements
### CRISP-DM (Telco churn)
- [x] All six phases implemented
- [x] Baseline logistic regression vs tree-based models (random forest, gradient boosting) compared
- [x] Precision, recall, F1, ROC-AUC, PR-AUC reported, with bootstrap CIs
- [x] Actionable retention recommendations (segment-level, with the campaign economics stated)
- [x] Streamlit churn app (interactive + batch)

### SEMMA (Adult income)
- [x] Sampling strategy and partitioning demonstrated (stratified 60/20/20; SMD representativeness checks)
- [x] Baseline + ≥ 2 predictive models (logistic regression, decision tree, gradient boosting)
- [x] Demographic subgroup performance assessment (sex, race, age, intersections; Wilson CIs)
- [x] Bias and ethics discussion (proxy ablation, mitigation trade-offs, intended-use restriction)
- [x] Scoring interface (interactive + batch, with input validation)

### KDD (Groceries)
- [x] Transaction preparation, missing/duplicate handling (759 duplicates removed; 0 missing)
- [x] Basket construction and one-hot encoding (transaction and customer level, verified by assertions)
- [x] Apriori frequent itemsets (support-sensitivity analysis)
- [x] Rules with support, confidence, lift (plus leverage and conviction)
- [x] Interpretation and business recommendations (trip level: well-supported negative result; customer level: inconclusive, 15 borderline rules labelled exploratory)
- [x] Rule exploration interface (Streamlit explorer)

## Root
- [x] Root README
- [x] Final verification: all three notebooks executed with 0 errors and outputs saved; tests 37 / 41 / 21 passed; all three apps passed a live health check (servers stopped afterwards); see each `reports/verification_log.md`

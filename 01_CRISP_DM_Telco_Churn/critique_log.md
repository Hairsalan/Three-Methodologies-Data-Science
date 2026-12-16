# Critique Log: CRISP-DM Telco Churn

**Process.** Each review was done by a separate reviewer agent started in a *fresh context*, with no access to the
author's conversation. It used the assignment's reviewer persona: a demanding methodological expert who
rejects generic explanations and unsupported claims. The reviewer worked read-only. It inspected the executed
notebook outputs, the source code and every report, and recomputed statistics from the raw data and saved model to
verify the claims. The persona exists only for the reviewing exercise. No reviewer credentials are claimed in the reports.

**Pre-review self-check (author).** Before cycle 1, the author compared narrative claims against computed values.
This found one wrong justification: `num_services` had been described as "fewer services → more churn", but the data
shows a non-monotonic relation (Spearman ρ = −0.005; 11% / 45% / 5% churn at 1 / 3 / 9 services). It was corrected,
and an LR-coefficient claim was verified by reloading the model.

---

## Review cycle 1

**Verdict: MAJOR REVISION.** The reviewer confirmed the core pipeline: the split is made before fitting, preprocessing is
inside the Pipeline, the threshold comes from OOF predictions, all headline numbers match the outputs, profit arithmetic
was recomputed, and the 11 tests pass. The findings and the changes made are below.

| ID | Section | Sev. | Reviewer finding (summary) | Change implemented |
|---|---|---|---|---|
| C1-P1-01 | Phase 1 | minor | Uncited claim that retention is cheaper than acquisition | Cited Verbeke et al. (2011) and stated it was not verified for this operator |
| C1-P1-02 | Phase 1 | minor | "PR-AUC clearly above prevalence" not numeric; "pre-registered" overclaims | Criterion now PR-AUC ≥ 2 × prevalence in §1.3 and in `SUCCESS_CRITERIA`; wording changed to "set before modeling" |
| C1-P1-03 | Phase 1 | minor | Plan lacks tools/techniques, dependencies, iteration points | Plan table extended with all three columns |
| C1-P1-04 | Phase 1/5 | minor | Criteria 2 and 4 missing from the verdict table | Verdict table §5.1h now has 6 rows, including the LR rule and leakage |
| C1-P2-01 | Phase 2 | minor | No initial data collection report / provenance | Collection report table (source used, equivalent source, date). Size and MD5 printed in §0 and recorded in `data/README.md` |
| C1-P2-02 | Phase 2 | minor | Duplicate analysis shallow (73 shared profiles, 18 label conflicts, 13 test twins) | Computed in the notebook (§2.4, §3) and discussed as irreducible noise / population property |
| C1-P2-03 | Phase 2 | minor | EDA on full data incl. test | Scope note: Phase 2 is descriptive. The gender decision is re-checked on the training split (V = 0.002, p = 0.87) |
| C1-P2-04 | Phase 2 | minor | "No association / irrelevant" claims absence from non-rejection | Reworded to "no association detected" everywhere (notebook, report, article) |
| C1-P2-05 | Phase 2 | minor | Subtask order 2.4 before 2.3 unexplained | Order explained in the phase header |
| C1-P3-01 | Phase 3 | **major** | Exit-time measurement leakage not examined | "Temporal validity / leakage caveat" added in Phase 3, §5.2, Limitations and the report. The claim is now "no leakage detectable with available data" |
| C1-P3-02 | Phase 3 | minor | Wrong SMOTE argument (ranking metrics "don't depend on resampling") | Replaced with the calibration / class-prior argument |
| C1-P3-03 | Phase 3 | minor | No Phase 3 visualisation | Added `p3_prepared_features_and_split.png` |
| C1-P3-04 | Phase 3 | minor | Blank `TotalCharges` with tenure > 0 would crash scoring | `clean()` imputes tenure × MonthlyCharges; new unit test |
| C1-P4-01 | Phase 4 | **major** | "Statistically indistinguishable" untested; rule uses LR SD | Paired fold-wise differences + Nadeau–Bengio corrected t-test added (p = 0.37, 0.52). Wording changed to "no significant difference detected (low power)". The declared rule was kept unchanged to avoid post-hoc changes |
| C1-P4-02 | Phase 4 | **major** | RF "regularised" claim contradicted; params truncated / not saved | Full params printed and saved to CSV. Text corrected: RF `max_depth=None`, `min_samples_leaf=20` and GB `learning_rate=0.03` are grid-edge optima. Grid widening deferred to the next iteration (not post-hoc) |
| C1-P4-03 | Phase 4 | minor | "Well-calibrated" asserted without evidence | Removed from §4.1. Calibration quantified in §5.1c |
| C1-P4-04 | Phase 4 | minor | One-hot coefficients interpreted without reference level | Contrasts and odds ratios added (Month-to-month vs Two year OR 3.38) |
| C1-P4-05 | Phase 4 | minor | PR-AUC selection vs profit criterion misaligned | Discussed in Phase 4 problems. Profit-difference CIs in §5.1b |
| C1-P5-01 | Phase 5 | **major** | Priority-assigned segments mis-stated rates (44.7% / 29.2% vs true 53.7% / 49.0%) | Segments defined independently and labelled as overlapping. Corrected rates propagated to observations, report and article |
| C1-P5-02 | Phase 5 | **major** | Payment recommendation built on near-zero importance; wrong explanation of correlated-feature importance | Full importance table with "distinguishable from 0" flag. Grouped permutation importance added. Conditional table (payment × contract). Recommendation 4 down-graded to "conditional association only". Explanation corrected |
| C1-P5-03 | Phase 5 | **major** | Calibration unquantified | Brier and ECE for all models, per-decile gap table. The causal "this is why" was softened |
| C1-P5-04 | Phase 5 | **major** | Recall criterion met only on point estimate; no CIs on recall/precision/F1/profit | Bootstrap CIs for all of them and paired differences. Verdict says "met on point estimate only" (CI 0.669–0.760) |
| C1-P5-05 | Phase 5 | **major** | Phase 5 missing Problems / Completion / Limitations; subtasks out of order | Phase restructured into 5.1a–h, 5.2, 5.3, and all three blocks added |
| C1-P5-06 | Phase 5 | minor | "Test set used once" inaccurate | Reworded: "no modeling decision is made on the test set" |
| C1-P5-07 | Phase 5 | minor | ($100, 15%) scenario contacts nobody | Sensitivity table now has a `contacted` column and an explicit outcome label. Text states it precisely |
| C1-P5-08 | Phase 5 | minor | "87–89% lack TechSupport or OnlineSecurity" wrong | Now "87.2% lack TechSupport and 89.2% lack OnlineSecurity" |
| C1-P5-09 | Phase 5 | minor | Gender / senior importance claims not shown; no allocation check | Full importance table printed. §5.1g allocation check by gender and senior status |
| C1-P6-01 | Phase 6 | **major** | App batch validation dead code (crash on missing column) | Validation in `batch_score.score` (raw columns checked before `prepare`, empty-file check). The app calls it and shows `st.error`. Two new tests |
| C1-P6-02 | Phase 6 | **major** | `psi` etc. notebook-only, untested; no categorical PSI | `psi` (numeric + categorical), `cramers_v`, `expected_calibration_error` moved to `src/` and tested. Reference data saved. Contract, InternetService and PaymentMethod monitored. Simulated-shift demo added |
| C1-P6-03 | Phase 6 | minor | Arbitrary 0.6 High cut-off | High = top decile of training OOF scores (0.656), stored in metadata |
| C1-P6-04 | Phase 6 | minor | No Problems block; thin project review | Problems block and experience-documentation table added |
| C1-NB-01 | Notebook | minor | Missing visuals in some phases; truncated params | Phase 3 figure added; params shown in full. Phase 1 and 6 are documented in tables (no natural plot), and Phase 6 includes a PSI demo |
| C1-NB-02 | Notebook | minor | Silent data source; version drift on Colab | Source, size and MD5 printed against a reference MD5. Exact versions in requirements and metadata |
| C1-CT-01 | Tests | **major** | Tests miss leakage guard, PR-AUC, `get_data`, edge cleaning, app error path, PSI / V | 11 new tests (now 22): PR-AUC hand calculation, blank charges, missing columns, empty file, Cramér's V, PSI, ECE, `get_data` local and fallback, preprocessing-fit leakage guard |
| C1-CT-02 | Code | minor | Action rules not customer-specific; fiber review not customer-level | Documented as heuristic in code, app caption and docs. Fiber review moved to business-level recommendations |
| C1-MR-01 | Report | **major** | Numbers claimed "from notebook" that were not | Spearman ρ, full-file batch count (2,452 / 707 High) now notebook outputs. Live server check and CLI output recorded in `reports/verification_log.md`. The report header says which source each number comes from |
| C1-MR-02 | Report | **major** | Iteration story unverifiable | This log records the self-check and both review cycles. The report lists the iterations explicitly |
| C1-MR-03 | Report | **major** | No per-phase problems / completion / limitations; RF/GB params missing | Report rewritten with these items per phase and a full hyperparameter table |
| C1-MR-04 | Report | minor | Mailed check called automatic | Fixed (mailed 19%, automatic 15–17%) |
| C1-MR-05 | Report | minor | Inherits segment / CI / "statistically tied" issues | Propagated |
| C1-MA-01..05 | Article | minor | "real" vs fictional; "oldest" process model; calibration overclaim; "statistical tie"; no references or code | All corrected. Code excerpt and references added |
| C1-DOC-01 | Docs | **major** | `critique_log.md` referenced but missing | This file |
| C1-DOC-02 | Docs | minor | HTTP 200 claim without evidence | `reports/verification_log.md` generated by `tools/verify_project.sh` |
| C1-DOC-03 | Docs | minor | Demo says five actions, notebook six | Aligned to six, with evidence grades |
| C1-DOC-04 | Docs | minor | Notebook-only `psi`; heavy requirements for hosting | Deployment guide uses `src.psi` with a code example. `app/requirements.txt` added |

**Re-verification after the changes:** notebook re-executed top to bottom (0 errors); `pytest`: 22 passed;
CLI and live-server check re-run (`reports/verification_log.md`).

---

## Review cycle 2

A second reviewer agent was started in a **fresh context**, with the same persona. It was given the cycle-1 table
as a checklist and told not to trust the author's change log. It verified every item itself: it read the outputs,
recomputed the Nadeau–Bengio t/p values, medians, PSI and the app default score, ran the tests, and fed malformed
inputs to the batch scorer.

### Part A: verification of the cycle-1 findings
**Resolved (confirmed by the reviewer):** 34 of 44 items, including every Phase 1–4 item. Also confirmed: the
correctness of the corrected t-test (variance × (1/k + 1/(k−1)), df = 4), the ECE formula and the paired bootstrap.

**Partially resolved:**

| Item | What was missing in cycle 2 |
|---|---|
| C1-P2-04, C1-MR-05 | One "gender is uninformative" sentence was left in the report. |
| C1-P5-02 | The grouped-permutation design was flawed (see C2-02). |
| C1-P5-06, C1-P5-07 | Two article sentences were stale. |
| C1-P5-09 | The senior recall gap was not discussed. |
| C1-P6-01 | Some malformed uploads still crashed the app. |
| C1-CT-01 | The test claims were broader than what the tests checked. |
| C1-MR-01 | Median tenure was not printed by any cell. |
| C1-DOC-02, C1-DOC-04 | The verification script and the monitoring snippet had defects. |

**Verdict: MINOR REVISION.** C2-01, C2-02 and C2-03 must be fixed before acceptance.

### Part B: new findings in cycle 2 and the corrections made

| ID | Sev. | Finding | Correction implemented | Verified by |
|---|---|---|---|---|
| C2-01 | **major** | Malformed uploads still crash the app (0-byte → `EmptyDataError`, binary → `UnicodeDecodeError`, text tenure → `TypeError`). Unknown levels, NaN and negative tenure are scored silently. | `batch_score.read_upload()` turns every parse failure into a `ValueError`. `validate_input()` in `src/` checks columns, emptiness, numeric types and ranges, blank / non-negative `TotalCharges`, and missing or unseen category levels *before* any transformation. The app wraps parsing and scoring in one `try` and shows `st.error`. | 14 new parametrised tests (0-byte, binary, ragged CSV, wrong columns, text / negative tenure, NaN charges, unknown Contract, NaN TechSupport, SeniorCitizen = 2, bad TotalCharges, real-CSV round trip). All pass. |
| C2-02 | **major** | Grouped permutation left `MonthlyCharges` (ρ = 0.99 with avg spend) alone and some features ungrouped. The "> 2 SD" rule was presented as significance. | Groups now follow the correlation structure. Every feature is in exactly one group (asserted in code). Result: tenure & charges 0.138, services 0.096, Contract 0.047. The column is renamed "mean > 2 SD (shuffle noise)" and the text says it is a screening rule, not a test. Recommendations 1 and 2 reworded. | Notebook re-executed, assertion passes. Numbers propagated to observations and report. |
| C2-03 | **major** | The PSI demo shift (month-to-month 55.1% → 76.9%) gives PSI = 0.218 < 0.25, so the declared alarm would not fire. | Categorical monitoring now uses PSI > 0.1 **or** a per-level share shift > 10 points (`max_share_shift`, new tested function). Numeric: > 0.1 investigate, > 0.25 retrain. The demo prints both rules firing; train vs test shifts are ≤ 0.008. | `test_max_share_shift`. Notebook output. Report and deployment guide updated. |
| C2-04 | minor | Recommendation 1 called Contract "one of the two strongest groups". | Now "second single feature, third group". | Notebook §5.3 |
| C2-05 | minor | Median tenure 10 / 38 and the positive TotalCharges coefficient were not printed. | Both printed (§2.3, §4). | Notebook outputs |
| C2-06 | minor | Article: "opened once", "almost nobody", "CIs overlap". Report: "uninformative". | All four reworded. The article explains break-even 1.33 > 1, so nobody is contacted. | Text |
| C2-07 | minor | Allocation check had no FPR / precision; the senior recall gap was undiscussed. | FPR and precision per group added. The senior recall gap (0.84 vs 0.67) and FPR (0.46 vs 0.19) are discussed as a business decision. | Notebook §5.1g, report |
| C2-08 | minor | "Leakage guard" and "app error path" overclaimed what the tests check. | Test renamed `test_preprocessor_statistics_come_only_from_fit_rows` and described as a mechanism check. The app's batch tab calls the same tested `read_upload` + `score`. README and walkthrough wording changed. | Text, tests |
| C2-09 | minor | Tools thought to be git-ignored; the server was never killed although the log said so; HTTP 200 overclaimed. | Checked: `tools/` scripts are *not* ignored (only scratch outputs now are). The script now stops the server and shows a failed health check afterwards. A note explains that HTTP 200 does not prove the script runs (AppTest does). | `reports/verification_log.md` regenerated |
| C2-10 | minor | Walkthrough stale (Phase 3 row, figure count, prefixes). | Fixed. | Text |
| C2-11 | minor | Monitoring snippet breaks on raw extracts and has no score column. | Snippet applies `prepare()`, scores, then runs PSI and share-shift. | `reports/deployment.md` |
| C2-12 | minor | Stale 0.6 High default. | `risk_band` now requires `high_cutoff`. App and CLI read it from the metadata (no fallback). Test updated. | Tests |
| C2-13 | minor | No "Results & observations" block in Phases 1, 3 and 6. | Added. | Notebook |
| C2-14 | minor | Dummy's ECE (0.017) is below LR's; references incomplete. | Caveat added (ECE cannot rank models here; Brier and the decile table carry the evidence). Nadeau & Bengio, Guo et al. and Siddiqi added to the references. | Notebook, report |
| C2-15 | minor | The paired CV test compares configurations selected on the same folds. | Stated as a limitation in Phase 4 and the report. | Text |

### Part C: limitations accepted as documented (not defects, per the reviewer)
- No timestamps, so exit-time leakage cannot be excluded.
- Campaign economics are assumed (sensitivity grid + pilot).
- Parsimony rule based on LR's fold SD (pre-declared; the paired test is reported alongside).
- RF/GB grid-edge optima deferred to the next iteration.
- Recall ≥ 0.70 met on the point estimate only.
- GB better on test PR-AUC but not adopted, by protocol.
- Fictional data and a single split.
- Cramér's V is bias-uncorrected.
- Heuristic action rules.
- Local-only deployment pinned to scikit-learn 1.7.2.

## Post-acceptance correction (found during the SEMMA project's review cycle 1)
The SEMMA reviewer showed that `expected_calibration_error` split *sorted rows* into equal-count bins, so tied
scores were assigned to bins by row order. For a constant predictor this reports spurious error. The same function was used
here, so C2-14's caveat ("dummy ECE 0.017 < LR's") was an artefact of the bug. The function now bins by score value
(equal-width bins, Guo et al. 2017), with a new unit test for tied scores. After re-execution: dummy 0.000, LR 0.024, RF 0.024,
GB 0.026. The caveat was rewritten in the notebook and report. No other result changed (notebook re-executed, 0 errors;
37 tests pass).

## Final status
**All cycle-2 corrections implemented and re-verified on 2026-12-16:**
- notebook re-executed top to bottom with 0 errors;
- `pytest` 37 passed with no warnings;
- the CLI scored 7,043 customers;
- the live server was healthy and then stopped (`reports/verification_log.md`).

Status: **accepted with the documented limitations above.** The reviewer's acceptance condition was fixing C2-01 to C2-03.
The fixes were verified by the author with the tests and outputs listed. A third independent review was not run.

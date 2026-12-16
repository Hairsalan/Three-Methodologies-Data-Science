# Applying CRISP-DM to Customer Churn Prediction: A Phase-by-Phase Methodology Report

**Dataset:** IBM Telco Customer Churn (7,043 customers × 21 attributes; fictional sample data)
**Primary artifact:** `notebooks/01_CRISP_DM_Telco_Churn.ipynb`. All model, data and statistical numbers below
come from its executed outputs. Deployment checks made outside the notebook (live server, CLI, tests) are
recorded verbatim in `reports/verification_log.md`. The review history is in `critique_log.md`.

---

## Abstract
We apply CRISP-DM to the question: *can we identify customers likely to leave a telecommunications provider and
generate actionable retention recommendations?* All six phases are carried out with their generic tasks, explicit
decisions and evidence. A tuned logistic regression (LR) was chosen by a parsimony rule declared before modeling.
Random forest (RF) and gradient boosting (GB) showed no significant cross-validated difference from it (corrected paired
t-test p ≥ 0.37). On a held-out test set LR reaches ROC-AUC 0.841 [95% CI 0.818–0.862] and PR-AUC 0.634
[0.580–0.683] (prevalence 0.265). At a profit-optimal threshold of 0.33 its recall is 0.717 [0.669–0.760] and its precision is 0.537.
Under explicit, stress-tested campaign assumptions, model-based targeting earns +$15,250 [$11.6k–$18.6k] on the
test customers, where blanket and random targeting lose money. Profit differences between the three learners are not
significant. New, month-to-month, fiber-optic customers without protection services form the critical
segment (70% churn). The model is delivered as a tested Streamlit scorer and batch CLI, with a drift-monitoring plan.

## 1. Introduction and methodology
CRISP-DM (Chapman et al., 2000) has six phases: Business Understanding, Data Understanding, Data Preparation, Modeling,
Evaluation and Deployment. Each has standard generic tasks, and there are feedback loops between them. The project
followed four principles:
(i) fix the success criteria before modeling;
(ii) keep the test set free of any modeling decision;
(iii) declare the model-selection rule and threshold method in advance;
(iv) state every assumption that the data does not support, and test how sensitive the results are to it.

**Iterations actually performed.**
1. While writing up Data Preparation, the justification for the constructed feature `num_services` was checked
   against the data and corrected. The relationship is non-monotonic, not "fewer services → more churn".
2. A critical review (cycle 1, `critique_log.md`) sent work back to Data Understanding (duplicate-profile analysis),
   Data Preparation (temporal leakage caveat), Modeling (paired tests, full hyperparameters), Evaluation (CIs,
   calibration metrics, independent segments, conditional analyses) and Deployment (input validation, tested monitoring code).

## 2. Phase 1: Business Understanding

| Generic task | Output |
|---|---|
| Determine business objectives | Rank customers by churn risk so that a limited retention budget reaches as many future churners as possible, and explain the drivers. Business criterion: targeting must beat contact-all, contact-none and random targeting in expected value. |
| Assess situation | Resources: one static CSV, Python. Constraints: no timestamps, fictional data. Risks: imbalance, leakage. **Costs and benefits are assumed (no campaign data exists):** contact $50, success rate 30%, value of a retained churner $500. Retention is commonly reported to be cheaper than acquisition (Verbeke et al., 2011); we did not verify this for this operator. |
| Data mining goals and success criteria | Classifier for P(churn \| x). Criteria fixed before modeling: (1a) ROC-AUC ≥ 0.80; (1b) PR-AUC ≥ 2 × prevalence; (2) beat the dummy, with LR preferred unless clearly beaten; (3) recall ≥ 0.70 at the operating threshold; (4) no detectable leakage. |
| Project plan | Five steps, each with tools, dependencies and explicit iteration points (notebook §1.4). |

The break-even churn probability is 50 / (0.3 × 500) = 1/3.

* **Problems & resolutions:** there was no cost data, so explicit assumptions were made and a sensitivity grid was added.
* **Completion:** all four generic tasks are documented and the assumptions are coded as variables.
* **Limitations:** the economics are illustrative.

## 3. Phase 2: Data Understanding
**Collect.** The IBM GitHub copy was used (same content as the Kaggle file). Retrieved 2026-12-15, 970,457 bytes,
MD5 (LF line endings) `3b0bfab28a8101b4e4fdd08025a5c235`.

**Describe.** 7,043 × 21. `Churn` = Yes for 1,869 customers (26.5%).

**Verify quality** (run before exploration, because exploration needs numeric charges):

| Check | Result |
|---|---|
| Duplicate IDs / explicit NaN | 0 / 0 |
| Rows identical apart from ID | 22 (kept: distinct customers) |
| Rows sharing their attribute profile (excluding label) | 73 in 33 groups; **18 groups have conflicting labels** (irreducible noise) |
| `TotalCharges` non-numeric | 11, all with tenure = 0 (structurally missing) |
| Service-field consistency | 0 violations |
| `TotalCharges / (tenure × MonthlyCharges)` | median 1.000 (1st–99th percentile 0.85–1.16) |

**Explore** (descriptive, all rows). Cramér's V with churn:
* Contract 0.41, OnlineSecurity 0.35, TechSupport 0.34, InternetService 0.32, PaymentMethod 0.30.
* No association detected for gender (V = 0.009, p = 0.47) or PhoneService (p = 0.32).

Churn rates by group:
* Contract: month-to-month 43%, two-year 3%.
* Internet: fiber 42%, DSL 19%.
* Payment: electronic check 45%, mailed check 19%, automatic methods 15–17%.
* Tenure: median 10 months for churners vs 38 for stayers.
* Contract × tenure: month-to-month in months 0–6 churn at 55%; two-year customers with ≤24 months at 0%.

![Churn rate by category](../figures/p2_churn_rate_by_category.png)

* **Problems & resolutions:** blank charges were traced to tenure 0; duplicate profiles were analysed and not removed.
* **Completion:** collection report, description, quality report, exploration figures and hypotheses are in place.
* **Limitations:** cross-sectional data; associations are not causal; Phase 2 uses all rows (descriptive only).

## 4. Phase 3: Data Preparation

| Generic task | Decision | Justification / evidence |
|---|---|---|
| Select | Drop `customerID`. Keep 19 attributes, including `gender`. | No association of gender with churn was detected; it is kept to measure this. On the training split alone: V = 0.002, p = 0.87. |
| Clean | Blank `TotalCharges` → 0 at tenure 0. Any blank with tenure > 0 → tenure × MonthlyCharges. `SeniorCitizen` → No/Yes. `Churn` → 1/0. | The missingness is structural. No rows are dropped. |
| Construct | `num_services`, `avg_monthly_spend` | Row-wise. `num_services` is non-monotonic (11% churn at 1 service, 45% at 3, 5% at 9; Spearman ρ = −0.005). |
| Integrate | n/a (single table) | — |
| Format | One-hot + standardisation inside a `Pipeline` (48 columns) | Fitted on training folds only. |
| Partition | Stratified 80/20 (5,634 / 1,409), seed 42, before fitting | Churn 0.2654 in both parts. 13 test rows (0.9%) have an attribute-identical twin in train (population property, not the same customer). |

Seven automated checks are asserted. SMOTE was rejected because resampling changes the learned class prior, and the
profit threshold needs probabilities that track real churn rates.

**Temporal leakage caveat.** For churners, tenure, charges and possibly the service and contract fields are measured
*at exit*. For active customers they are measured *to date*. Without timestamps this label-dependent measurement cannot be
excluded, so we claim only "no leakage detectable with the available data". Real-world performance may be lower.

* **Problems & resolutions:** the `num_services` justification was corrected; `TotalCharges` collinearity (ρ = 0.89 with tenure) was handled by interpreting drivers through grouped permutation.
* **Completion:** all checks pass and the figure `p3_prepared_features_and_split.png` is produced.
* **Limitations:** the features are simple, and temporal validity is unverifiable.

## 5. Phase 4: Modeling
**Techniques.** Dummy (prior), LR (required baseline), RF, histogram GB.

**Test design.** Stratified 5-fold CV on the training set, pre-declared grids (LR 8, RF 18, GB 12 configurations),
selection metric PR-AUC. Rule: take the highest CV PR-AUC, but prefer LR if the leader is within one fold-SD of LR.
The threshold maximises expected profit on out-of-fold (OOF) training predictions.

| Model | Tuned hyperparameters | CV PR-AUC | CV ROC-AUC | OOF profit threshold |
|---|---|---|---|---|
| Dummy | strategy = prior | 0.265 ± 0.000 | 0.500 | 0.50 (n/a) |
| **LR** | C = 0.1, class_weight = None | 0.660 ± 0.019 | 0.845 ± 0.012 | **0.33** |
| RF (300 trees) | max_depth = None, min_samples_leaf = 20 (grid edge), class_weight = None | 0.663 ± 0.018 | 0.847 ± 0.009 | 0.36 |
| GB | learning_rate = 0.03 (grid edge), max_leaf_nodes = 15, l2 = 0 | 0.664 ± 0.027 | 0.849 ± 0.011 | 0.35 |

**Selection.** GB leads by 0.0048 < 0.019, so the rule selects LR. **Paired fold-wise evidence:** mean differences vs LR
are RF +0.0031 and GB +0.0048. Nadeau–Bengio corrected t-tests give p = 0.37 and p = 0.52, so no significant difference was detected
(low power with k = 5). For LR the profit-optimal threshold, the F1-optimal threshold and the break-even (1/3) coincide.

**Interpretation (contrasts, because full one-hot coding with L2 has no reference level).** Adjusted odds ratios:
* Month-to-month vs two-year 3.38; one-year vs two-year 1.69.
* Fiber vs DSL 1.93.
* Electronic check vs credit card 1.51.
* No TechSupport vs TechSupport 1.46.

* **Problems & resolutions:**
  * Grid-edge optima for RF and GB were noted. The grids were not widened after seeing results, to avoid post-hoc tuning.
  * The selection metric (PR-AUC) differs from the business metric (profit). This is addressed with profit CIs in Phase 5.
* **Completion:** four techniques were run under one design; the rule was applied; the threshold was set without test data.
* **Limitations:** small grids; single-level CV; the paired test compares *selected* configurations chosen on the same folds, which is slightly optimistic for the larger grids.

## 6. Phase 5: Evaluation
No modeling decision used the test set. It is used for evaluation and description only.

| Model | Thr. | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE | Test profit |
|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0.50 | 0.000 | 0.000 | 0.000 | 0.500 | 0.265 | 0.195 | 0.000 | $0 |
| **LR** | **0.33** | 0.537 | 0.717 | 0.614 | 0.841 | 0.634 | 0.138 | 0.024 | $15,250 |
| RF | 0.36 | 0.563 | 0.698 | 0.623 | 0.844 | 0.653 | 0.136 | 0.024 | $15,950 |
| GB | 0.35 | 0.571 | 0.666 | 0.615 | 0.848 | 0.660 | 0.135 | 0.026 | $15,550 |

**Uncertainty (1,000 bootstrap resamples).** LR 95% CIs:
* ROC-AUC [0.818, 0.862]; PR-AUC [0.580, 0.683].
* Precision [0.492, 0.578]; recall [0.669, 0.760].
* Profit [$11,599, $18,601].

Paired differences vs LR:

| Comparison | ΔPR-AUC | Δprofit | Δrecall |
|---|---|---|---|
| GB − LR | [+0.005, +0.049] | [−$1,100, +$1,651] | [−0.084, −0.022] |
| RF − LR | [+0.000, +0.038] | [−$500, +$1,800] | — |

GB ranks slightly better, but the business value of the three models is indistinguishable.

**Calibration.** The deciles lie close to the diagonal. ECE (10 equal-width bins) is 0.024–0.026 for all three models, so it does not separate them. The constant dummy is calibrated by construction (ECE 0.000) but useless, so the Brier score, which also rewards discrimination, is the more informative summary. LR's largest gap is −0.072 (predicted 0.469 vs observed 0.397), and it is
calibrated near the threshold (0.341 vs 0.326).

**Business value.** On the test set at the base assumptions:
* Model, 499 contacts: +$15,250.
* Contact everyone: −$14,350.
* Random 499 customers: about −$5,200.
* Contact nobody: $0.

In the 3 × 3 sensitivity grid the model policy is best in 8 of 9 cases. In the ninth ($100, 15%) the optimal threshold
(0.87) is above the maximum test score (0.857), so no one is contacted, which is the correct decision.

**Drivers.**
* Single-feature permutation importance distinguishable from 0: tenure, Contract, TechSupport, OnlineSecurity.
* PaymentMethod, gender and SeniorCitizen are not distinguishable from 0.
* Grouped permutation (PR-AUC drop; every feature in exactly one group): tenure & charges 0.138, services (phone, internet, add-ons) 0.096, Contract 0.047, PaperlessBilling 0.010, PaymentMethod 0.005 ± 0.006, demographics 0.004. The '> 2 SD' screen uses permutation-repeat noise only, not test-sample uncertainty.

**Segments** (independent, overlapping):

| Segment | Customers | Churn rate |
|---|---|---|
| New fiber month-to-month | 916 | 70.2% |
| Month-to-month + electronic check | 1,850 | 53.7% |
| Internet without security and support | 2,553 | 49.0% |
| Two-year contract | 1,695 | 2.8% |

**Conditional checks.**
* Within month-to-month contracts, electronic check churns at 53.7% vs 32–34% for the other methods.
* Among fiber month-to-month customers, 60.7% churn without either protection service vs 28.0% with both.

**Allocation.** Gender: targeting 35.7% vs 35.2%, recall 0.715 vs 0.718, FPR 0.217 vs 0.229. Seniors are targeted at 62.6% vs 30.3% (churn 44.1% vs 23.3%), with recall 0.837 vs 0.674 and FPR 0.460 vs 0.191. Almost half of non-churning seniors receive offers. That is low-harm for a benefit, but it is costly and needs a business decision.

**Success criteria.** All met:
* ROC-AUC 0.841 ≥ 0.80.
* PR-AUC 0.634 ≥ 0.531.
* Dummy beaten and the LR rule applied.
* Recall 0.717 ≥ 0.70 (point estimate only; the CI lower bound is 0.669).
* Leakage checks pass, with the temporal caveat.
* Profitable policy.

![ROC and PR](../figures/p5_roc_pr_curves.png)
![Confusion, calibration, gains](../figures/p5_confusion_calibration_gains.png)

**Recommendations, graded by evidence.**

| # | Recommendation | Evidence |
|---|---|---|
| 1 | 12-month contract offers for month-to-month customers | Model (Contract importance, OR 3.38) + EDA |
| 2 | Early-tenure onboarding (months 0–12) | Model (tenure strongest single feature; tenure & charges strongest group) + EDA (55% in months 0–6) |
| 3 | Security / support trials for at-risk internet customers | Conditional EDA (60.7% vs 28.0%) + services-group importance |
| 4 | Autopay incentive | Conditional association only (53.7% vs 32–34% within month-to-month); weak model evidence. Lower priority |
| 5 | Fiber value-for-money review (product/network level) | EDA |
| 6 | Target scores ≥ 0.33; re-tune as real costs become known | Profit and sensitivity analysis |

**Review and next steps.** Deploy as a pilot with a randomised control group, monitor drift, and in the next iteration
widen the RF/GB grids and use time-stamped data.

* **Problems & resolutions:** segment rates were initially priority-assigned and are now independent; calibration is now quantified; the payment recommendation was down-graded.
* **Completion:** all 5.1–5.3 tasks are done.
* **Limitations:** one split of one snapshot; importance is not causation; the profit figures depend on the assumptions.

## 7. Phase 6: Deployment

| Generic task | Output |
|---|---|
| Plan deployment | `models/churn_model.joblib` (2 kB Pipeline) + `model_metadata.json` (threshold 0.33, High cut-off 0.656 = top OOF decile, metrics, versions). Streamlit app with single-customer scoring, heuristic suggestions and validated CSV batch upload. CLI `app/batch_score.py`. |
| Verification | Reload reproduces predictions exactly. The raw-row serving path matches. In-notebook full-file scoring: 7,043 customers, 2,452 flagged (707 High). Tests: 37 passed (cleaning, metrics vs hand calculations, PSI, share shift, ECE, Cramér's V, data-source fallback, a mechanism check that preprocessing statistics come only from the rows it is fitted on, input validation incl. 0-byte, binary, ragged, unknown-level and out-of-range uploads, artifacts, Streamlit AppTest of the single-customer tab). Live server health check and CLI output are in `verification_log.md`. |
| Monitoring & maintenance | `psi()` in `src/` for numeric and categorical features, against `models/monitoring_reference.csv`. Train vs test PSI ≤ 0.013 for all monitored features. A simulated shift of the month-to-month share from 55.1% to 76.9% gives PSI(Contract) = 0.218, which is *below* the textbook 0.25 alarm. So categorical features use PSI > 0.1 **or** a per-level share shift > 10 points (`max_share_shift`); both fire on this demo. Performance, uplift and retraining triggers are defined. |
| Final report / review | This report; the Medium article; an experience-documentation table in the notebook §6.4. |

* **Problems & resolutions:** the batch validation crashed on malformed input and is fixed and tested; monitoring code moved into `src/`; the arbitrary High cut-off was replaced.
* **Completion:** all items in the table above are done.
* **Limitations:** local only; **not publicly deployed**; tied to scikit-learn 1.7.2.

## 8. Limitations (overall)
1. The data is a fictional teaching sample.
2. There is no time dimension, so exit-time leakage cannot be excluded and out-of-time validation is impossible.
3. The economics are assumed.
4. The drivers are associational.
5. The grids are small and two optima lie at a grid edge.
6. Recall meets its target only on the point estimate.
7. Seniors receive offers about twice as often (justified by their churn rate, but this needs a business decision).

## 9. Conclusion
The business framing of CRISP-DM shaped the technical choices: PR-AUC for selection, a profit-based threshold, a parsimony rule,
and CIs on business value. The selected model meets every success criterion set before modeling (recall on its point
estimate only). It turns into a retention playbook in which each recommendation states how strong its evidence is. The most
valuable next iteration is better data (time stamps, real campaign responses from a randomised pilot), not a more complex
algorithm.

## References
1. Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
2. Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proc. PADD*, 29–39.
3. IBM Telco Customer Churn dataset. https://github.com/IBM/telco-customer-churn-on-icp4d
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR* 12, 2825–2830.
5. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot on imbalanced datasets. *PLoS ONE* 10(3).
6. Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
7. Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning* 52, 239–281.
8. Verbeke, W. et al. (2011). Building comprehensible customer churn prediction models with advanced rule induction techniques. *Expert Systems with Applications* 38(3).
9. Guo, C. et al. (2017). On calibration of modern neural networks. *ICML* (expected calibration error).

# Predicting Income Level with SEMMA: Methodology Report

*Project 2 of a three-methodology data-mining assignment. Every number in this report comes from the executed notebook
`notebooks/02_SEMMA_Adult_Income.ipynb` (seed 42). Section numbers (§) refer to that notebook.*

## 1. Introduction and research question

**Research question.** Can demographic and employment attributes recorded in the census predict whether a person's
annual income exceeds $50K? How does such a model perform across demographic groups (sex, race, age)?

**Why SEMMA.** SEMMA (SAS Institute) is a *data-centred* sequence: **S**ample, **E**xplore, **M**odify, **M**odel,
**A**ssess. Unlike CRISP-DM it does not include business understanding or deployment. It starts from a given dataset and
ends with an assessed model. That fits a well-defined predictive question on a fixed extract. Two SEMMA features shape
this project:
* the **train / validation / test partition** design, created in Sample;
* the **Assess** phase as a distinct comparison of models on held-out data. Here it also covers subgroup and fairness assessment.

Framing (research question, intended use) and the scoring interface lie *outside* SEMMA. They are labelled as such in
the notebook ("Introduction", "Beyond SEMMA").

**Dataset.** UCI Adult (Becker & Kohavi, 1996), identical to the Kaggle `adult-census-income` file: 32,561 records,
14 attributes and the binary target `income`. Missing values are coded as `?`. Provenance (sizes, MD5) is in `data/README.md`.

## 2. Phase 1: Sample (§1)

**Purpose.** Decide which records are analysed and create partitions with separate roles: learning (train), tuning and
selection (validation), and an unbiased final check (test). Every partition must represent the population.

**Subtasks and what was done.**

| Subtask | Done | Why |
|---|---|---|
| 1.1 Population and unit | One record = one person in the 1994 extract. Target: income >50K. | Defines what the partitions must represent. |
| 1.2 Quality gate for sampling | **24 exact duplicates** removed, leaving 32,537 records (24.09% positive). | All 15 columns are identical, including the census weight `fnlwgt`, so chance coincidence is implausible. Duplicates in two partitions would leak. |
| 1.3 Sampling strategy | All records used (no subsample needed: models train in seconds). Simulation of 500 samples of n = 1,000: SRS vs proportional stratified (income × sex). | Shows *empirically* what stratification buys. |
| 1.4 Partitioning | 60 / 20 / 20 stratified on income × sex: 19,522 / 6,507 / 6,508. Disjointness asserted. | SEMMA's train/validate/test design. Stratification fixes the class balance and the sex mix needed for subgroup assessment. |
| 1.5 Representativeness | χ² tests (5 categorical variables, 3 partitions), KS (train vs rest), standardized mean differences | Formal check, not assumption. |
| Oversampling? | **Not used.** | 24% positives is a moderate imbalance, handled by threshold choice and PR-AUC. Oversampling would distort calibrated probabilities. |

**Results.**
* Simulation: SRS gives SD 0.0133 for the >50K rate and 0.0147 for the female share. Stratification gives 0 for both, by
  construction. For variables *not* stratified on, the gain is modest: SD ratio 0.98 (mean age) and 0.84 (married share,
  which is correlated with income). Figure `s1_sampling_design_variance.png`.
* Partitions: >50K rate 0.2409 / 0.2410 / 0.2409; female share 0.3308 / 0.3307 / 0.3308; non-White 0.145 / 0.144 / 0.149;
  missing occupation 5.6% / 5.8% / 5.6%.
* Primary evidence: all |SMD| ≤ 0.014 (negligible < 0.1). Secondary: no χ²/KS test rejects at α = 0.05 (χ² p-values 0.11 (race),
  0.91, 0.85, 0.36, 0.89; KS 0.37 (age), 0.25 (hours), 0.55 (education_num)). Non-rejection is expected under random splitting and
  is not proof of equivalence. The KS p-value for capital_gain is uninformative because of ties (92% zeros).

**Problems & resolutions.**
* The Kaggle and UCI copies differ in format (header, dotted names, leading spaces). `load_raw()` normalises both.
* Duplicates are removed *before* splitting.
* Stratifying on race × sex × income would create tiny strata, so we stratify on income × sex and *check* race afterwards.

**Completion criteria.** Population defined; duplicates handled; design justified by simulation; disjoint partitions;
representativeness checked (SMDs). All met (§1 outputs).

**Limitations.** The extract is a non-random 1994 subset of the Census. Representativeness *of the partitions with respect
to the extract* is shown, not representativeness of any current population.

## 3. Phase 2: Explore (§2), training partition only

**Purpose.** Understand distributions, quality, relationships and anomalies so that each Modify action is evidence-based.
Validation and test records are **not** explored.

**Subtasks.** 2.1 univariate profiles · 2.2 missingness and anomalies · 2.3 redundancy · 2.4 bivariate relationships ·
2.5 importance screen · 2.6 sensitive attributes and proxies.

**Results.**
* **Target:** 24.1% positive. A majority-class rule reaches 75.9% accuracy, so accuracy alone is misleading.
* **Skew:** capital_gain skewness 11.96 with 91.6% zeros; capital_loss 4.64 with 95.3% zeros; fnlwgt 1.46; the others are near-symmetric.
* **Missingness is structured:** workclass is missing in 1,099 rows and occupation in 1,102. **All 1,099 rows missing
  workclass also miss occupation**; the 3 extra rows are `Never-worked`. The >50K rate is 10.3% with occupation missing
  vs 24.9% with it known, so the missingness is informative (not MCAR) and is kept as a category.
* **Anomalies:** 95 rows have capital_gain = 99,999 (a top-code), and all of them earn >50K. 52 rows have 99 hours per week; maximum age is 90.
* **Redundancy:** education ↔ education_num is an exact 1:1 mapping.
* **Proxy structure:** `Husband` = 7,898 men / 0 women; `Wife` = 938 women / 1 man. Relationship encodes sex.
* **Mutual information:** relationship 0.116, marital_status 0.109, capital_gain 0.084, age 0.065, education_num 0.064,
  occupation 0.064, hours 0.042, capital_loss 0.036, sex 0.026, fnlwgt 0.017, workclass 0.014, native_country 0.007, race 0.006.
* **Base rates:** men 30.6% vs women 10.9%. White 25.5%, Asian-Pac-Islander 28.0%, Black 12.7%, Amer-Indian-Eskimo
  12.1% (n = 173), Other 8.6% (n = 175).

Figures: `s2_numeric_distributions`, `s2_income_rate_by_category`, `s2_mutual_information`, `s2_sex_race_base_rates`.

**Problems & resolutions.** `?` markers would otherwise appear as a valid category; `load_raw` converts them to NaN. The
joint missingness pattern led to a shared `Unknown` category instead of imputation. The top-code is kept, because it
carries signal, and compressed in Modify.

**Completion criteria.** All 14 attributes profiled; missingness and mechanism examined; anomalies, redundancy,
relationships, importance and proxies analysed; every Modify action cites an Explore finding. Met.

**Limitations.** Univariate and bivariate only; MI estimates for continuous variables depend on the k-NN estimator.

## 4. Phase 3: Modify (§3)

| Explore finding | Modify action | Why |
|---|---|---|
| Informative joint missingness | `Unknown` category for workclass / occupation / native_country | Deleting about 7% of rows or imputing the mode would erase signal |
| Tiny levels `Without-pay`, `Never-worked` | Merge into `No-pay` | Unstable estimates |
| 7 marital levels, 3 income regimes | `marital_group`: Married / Previously-married / Never-married | Fewer parameters, same signal |
| 41 countries, about 90% US | `native_region`: US / Non-US / Unknown | Most levels too rare |
| Extreme skew, top-code | `log1p(capital_gain)`, `log1p(capital_loss)` | Compresses outliers for the linear model |
| education ≡ education_num | Drop `education` | Exact redundancy |
| fnlwgt is a sampling weight (MI 0.017) | Drop | Not a personal attribute |
| Sex encoded by proxies; fairness question | Two feature sets: **full** and **unaware** (no sex, race) | Lets Assess measure what unawareness achieves |

Scaling (StandardScaler) and one-hot encoding are fitted **inside the model pipeline on the training partition only**.
Result: 12 columns → 47 encoded features. capital_gain skew drops from 11.96 to 3.08 and no missing cells remain
(figure `s3_modify_effects`).

**Completion criteria.** Each action traceable to Explore; no missing values; encoders fitted on train only; two
feature sets defined. Met.
**Limitations.** Country grouping loses detail (e.g. Mexico, about 2%); log1p does not undo the 99,999 top-code.

## 5. Phase 4: Model (§4)

**Candidates.** Majority-class baseline, logistic regression (C grid), decision tree (depth × min-leaf grid), and histogram
gradient boosting (learning rate × trees × leaves, with `early_stopping=False` set explicitly). Each is fitted on train and scored on
validation, for both feature sets: **132 configurations** (`models/validation_tuning_log.csv`).

**Pre-declared rules.** (1) Algorithm and hyperparameters by validation PR-AUC. (2) Deploy the *unaware* version unless it loses
more than 0.01 validation PR-AUC. (3) Threshold = validation F1 maximum.

**Results (validation PR-AUC).**

| Algorithm | Full features | Unaware features |
|---|---|---|
| Gradient boosting | 0.8295 (lr 0.02, 800 trees, 15 leaves) | 0.8284 (lr 0.1, 200 trees, 15 leaves) |
| Decision tree | 0.7773 (depth 16, leaf 50) | 0.7769 |
| Logistic regression | 0.7415 (C = 0.1) | 0.7397 |
| Baseline | 0.2410 | 0.2410 |

**Rule 1 → gradient boosting. Rule 2 → unaware** (loss 0.0011). **Rule 3 → threshold 0.36.**

The tree's root split is `marital_group = Married`. Unmarried people are then split on capital gain (above about $7,200), married
people on education ≥ 13 years. LR's largest coefficients are relationship = Wife (+1.32), Married (+1.17), Exec-managerial (+0.77),
education (+0.73 per SD), Own-child (−0.92) and Never-married (−0.84). Only within-variable differences are interpretable (full one-hot, L2).

**Problems & resolutions.**
* *Hidden early stopping (found in review cycle 1).* scikit-learn's default `early_stopping='auto'` switches on above 10,000
  training rows. The first version's "400-iteration" model therefore stopped at 222 trees and held back 10% of the training
  rows. It is now set to `False`, so the number of trees is what the grid says.
* *Grid edges.* After widening (cycle 1, validation only), LR and the tree have interior optima. Boosting's optimum lies on the
  learning-rate × trees ridge at the grid edge, where the best configurations differ by only about 0.002 PR-AUC. The optimum is flat.
* Deep trees overfit; the depth/leaf grid shows the trade-off (`s4_tree_tuning`).

**Completion criteria.** Baseline and three models trained; all configurations scored; rules applied mechanically; threshold fixed
before test. Met.
**Limitations.** A single validation split: the absolute PR-AUC of one configuration has sampling noise of about ±0.015, paired differences between configurations far less, and seed/subsample variability is about ±0.003. Boosting's optimum lies on a flat edge (a beyond-edge probe found no better setting).

## 6. Phase 5: Assess (§5)

### 6.1 Predictive performance (test partition, 6,508 records)
See the table in `README.md` / `models/test_metrics_all_models.csv`. Selected model: ROC-AUC 0.928 [0.921, 0.934], PR-AUC 0.829
[0.814, 0.845], precision 0.690, recall 0.774, F1 0.729 [0.713, 0.746], accuracy 0.862. These are 1,000-resample bootstraps of test rows
for the fitted model, so they capture test-sample uncertainty only. Seed/subsample variability is about ±0.003 PR-AUC (learning curve).
* **Paired bootstrap ΔPR-AUC:** vs LR [+0.077, +0.107]; vs tree [+0.036, +0.053]; vs the same algorithm *with* sex and race
  [−0.003, +0.002]. At their own thresholds, the unaware model has higher recall (Δ [+0.034, +0.055]) and lower accuracy
  (Δ [−0.015, −0.006]). There is no detectable F1 difference ([−0.012, +0.004]).
* **Calibration:** ECE (10 equal-width bins) GB 0.005, tree 0.011, LR 0.013. The constant baseline scores 0.000 (calibrated by construction,
  useless). Brier: GB 0.089, tree 0.100, LR 0.107, baseline 0.183. The bootstrap interval for GB's ECE, [0.006, 0.016], lies above the point
  estimate, reflecting ECE's upward small-sample bias. Equal-frequency binning was replaced in cycle 1 because it split tied scores arbitrarily.
* **Lift:** top decile GB 3.88×, tree 3.69×, LR 3.44× (`s5_roc_pr_lift_calibration`).
* **Learning curve** (same regime at every size, 3 subsamples): LR is flat from about 4,000 rows. Boosting rises 0.816 → 0.821 → 0.825 → 0.828
  from 7.8k to 19.5k rows (SD about 0.003). The training sample is adequate for model comparison but not saturated for boosting.
* **Permutation importance (PR-AUC drop):** log capital gain 0.251, marital group 0.157, education 0.055, age 0.048, log capital loss 0.046,
  occupation 0.030, hours 0.024, relationship 0.010, workclass 0.005, native region 0.001.

### 6.2 Demographic subgroup assessment
Threshold 0.36, unaware model, test partition. Wilson 95% CIs (`models/subgroup_metrics.csv`, figure `s5_subgroup_metrics` with error bars).

| Group | n | positives | base rate | selection rate [CI] | TPR [CI] | FPR | precision |
|---|---|---|---|---|---|---|---|
| Male | 4,355 | 1,332 | 0.306 | 0.344 [0.330, 0.358] | 0.784 [0.761, 0.805] | 0.150 | 0.698 |
| Female | 2,153 | 236 | 0.110 | 0.122 [0.109, 0.137] | 0.716 [0.655, 0.770] | 0.049 | 0.643 |
| White | 5,541 | 1,428 | 0.258 | 0.289 | 0.779 [0.756, 0.799] | 0.119 | 0.695 |
| Black | 662 | 75 | 0.113 | 0.124 | 0.667 [0.554, 0.763] | 0.055 | 0.610 |
| Asian-Pac-Islander | 195 | 50 | 0.256 | 0.292 | 0.740 [0.604, 0.841] | 0.138 | 0.649 |
| Amer-Indian-Eskimo | 71 | 8 | 0.113 | 0.169 | 1.000 [0.676, 1.000] | 0.063 | 0.667 |
| Other | 39 | 7 | 0.179 | 0.179 | 0.857 [0.487, 0.974] | 0.031 | 0.857 |

* **Sex:** demographic parity ratio 0.36 (difference 0.221, bootstrap CI [0.204, 0.242]). TPR gap 0.068 (CI [0.012, 0.127]); FPR gap 0.101
  ([0.085, 0.116]). Within-group ROC-AUC is higher for women (0.945 vs 0.911): ranking works for women, but the shared threshold sits
  differently relative to their score distribution.
* **Race:** the all-groups equal-opportunity difference (0.333) is driven by groups with 7–8 positives, whose CIs span most of [0.5, 1].
  A sensitivity view restricted to groups with ≥ 30 positives (chosen after seeing results) gives 0.112.
* **Age (ordered):** TPR 17–25 0.370 [0.215, 0.558]; 26–35 0.650 [0.597, 0.700]; 36–45 0.834; 46–55 0.813; 56–65 0.791; 66+ 0.733.
  26–35-year-olds are clearly under-served relative to 36–55 (non-overlapping CIs).
* **Intersectional:** White men TPR 0.785; Black women 0.556 (18 positives); Asian-Pac-Islander women 0.143 (7 positives). Descriptive only.
* **Proxy analysis and ablation:** the unaware features predict sex with ROC-AUC 0.935 (0.860 without `relationship`), so sex
  information is *available*. Re-fitting without the proxies (deployed hyperparameters, each variant with its own validation threshold;
  paired bootstrap CIs of the changes): without `relationship` the TPR gap widens (0.068 → 0.138, Δ CI [+0.026, +0.115]) because women's
  recall falls (0.716 → 0.636). Without `relationship` and `marital_group` the selection gap (0.221 → 0.143, Δ CI [−0.097, −0.062]) and FPR gap
  (0.100 → 0.020, Δ CI [−0.100, −0.063]) narrow, PR-AUC drops to 0.762, and the TPR-gap change is undetermined (Δ CI [−0.023, +0.117]).
  Proxy removal is therefore a trade-off, not a fix. The sources of the remaining disparity were not decomposed; no causal attribution is made.
* **Mitigation experiment (post-processing, Hardt et al. 2016):** per-sex thresholds chosen on validation (men 0.37, women 0.25) give a test
  TPR gap of −0.014 (from +0.068) and an FPR gap of 0.058 (from 0.100). F1 is 0.720 vs 0.729. The selection-rate gap is still 0.174, and the precision
  gap widens from 0.055 to 0.167.

### 6.3 Bias and ethical limitations
* **Label bias:** the label encodes 1994 pay structures, including the gender pay gap. Accurate prediction reproduces them.
* **Unawareness is insufficient, and proxy removal is a trade-off:** shown directly by the ablation above.
* **Fairness criteria compete.** Because selection rate = TPR·base + FPR·(1 − base), equal selection rates and equal TPR *and* FPR
  cannot coexist for an informative classifier when base rates differ. Calibration within groups and equal error rates also conflict
  (Kleinberg et al., 2016; Chouldechova, 2017). Choosing a criterion is a policy decision. Group-specific thresholds may be unlawful
  in some domains (disparate treatment).
* **Small groups:** several race and age groups have CIs too wide for conclusions.
* **Temporal shift:** $50K in 1994 is about $105K in 2024 dollars (CPI). The model must not be applied to current populations.
* **Census categories:** binary sex and five race categories, inherited from the source.
* **Use:** suitable for teaching and aggregate analysis; **not** for individual decisions. The app shows this warning on every page.

### 6.4 Assessment decision (§5.9)
Pre-declared criteria: validation ROC-AUC ≥ 0.85 (0.928 ✔); test ROC-AUC ≥ 0.85 (0.928 ✔); PR-AUC above the baseline by a margin > 0.20
(0.829 vs 0.241 ✔); F1 above baseline (0.729 vs 0 ✔); subgroup assessment documented ✔. Carried forward to the scoring interface with the stated restrictions.

**Problems & resolutions (Assess).** Small groups dominated the max–min gap measures, so per-group Wilson CIs were added and the ≥ 30-positive
view is labelled a sensitivity analysis. Review cycle 1 found and fixed the hidden early stopping, the ECE tie-handling bug and the untested
proxy claim. **Transparency:** the wider grids, the ablation, the CIs and the sensitivity views were added after test results had been
inspected. Model selection itself used validation data only.

## 7. Scoring interface (beyond SEMMA)
`models/income_model.joblib` (pipeline) + `model_metadata.json` (features, threshold 0.36, test and fairness metrics, intended use,
versions). Reload reproduces test predictions exactly, and the raw-row → `modify` → model path matches (§ "Beyond SEMMA").
* `app/streamlit_app.py`: single-person form (sex and race are *not* inputs), CSV batch scoring, and a model & fairness tab, with a
  permanent intended-use warning.
* `app/batch_score.py`: CLI. It reads CSVs with Kaggle- or UCI-style headers, or the raw headerless UCI layout with or without the label.
* `validate_input()` rejects unknown category levels (including countries), non-integer or out-of-range numbers, missing required values,
  Husband/Wife records with a non-married status (never observed in the data), missing columns and unparseable files.
* Verification: 41 pytest tests, including an AppTest of the form, a test that sex and race cannot change a score, and malformed uploads. CLI and
  live server checks are in `reports/verification_log.md`. **Not deployed publicly.**

## 8. Findings and conclusion
1. Census attributes predict >50K income well (ROC-AUC 0.928, PR-AUC 0.829 vs 0.241 baseline). Gradient boosting beats LR and a single
   tree on this test partition, with paired CIs excluding 0.
2. The main signals are capital gains, marital status / relationship, education and age, consistently across MI, tree splits,
   coefficients and permutation importance.
3. Excluding sex and race causes no detectable ranking loss and achieves little for fairness. Removing the obvious proxies trades gaps
   against each other and against accuracy (see the ablation CIs).
4. The model selects men about 3× as often and misses high-earning women more often (TPR gap CI excludes 0). Post-processing can
   equalise TPR at about 0.01 F1, but not selection rates, and it widens the precision gap.
5. SEMMA's structure (representative partitions, train-only exploration, finding-driven modifications, validation-based selection,
   a separate Assess phase) gave an auditable path. Its lack of a business or ethics phase had to be compensated within Assess.

## 9. Limitations (overall)
1994 data; a filtered extract; a single validation split; a flat grid-edge optimum for boosting; bootstrap CIs that cover test-sample noise only;
small subgroup samples; observational fairness metrics that inherit label bias; census sex/race codings; analyses added after test
inspection (documented); no deployment monitoring (SEMMA ends at Assess).

## References
1. SAS Institute. *SAS Enterprise Miner: SEMMA*. SAS documentation.
2. Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
3. Kohavi, R. (1996). Scaling up the accuracy of naive-Bayes classifiers: a decision-tree hybrid. *Proc. KDD-96*, 202–207.
4. Azevedo, A., & Santos, M. F. (2008). KDD, SEMMA and CRISP-DM: a parallel overview. *IADIS European Conf. Data Mining*.
5. Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS*.
6. Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). Inherent trade-offs in the fair determination of risk scores. arXiv:1609.05807.
7. Chouldechova, A. (2017). Fair prediction with disparate impact. *Big Data*, 5(2), 153–163.
8. Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
9. Guo, C., et al. (2017). On calibration of modern neural networks. *ICML*.
10. Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. *NeurIPS*.
11. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.

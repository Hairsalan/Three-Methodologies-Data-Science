@@sample
* **Population.** 32,561 records, of which 24 are exact duplicates (all 15 columns identical, including the census weight
  `fnlwgt`, which makes chance coincidence implausible). After removing them: **32,537 records, 24.09% >50K**.
* **Sampling-design simulation (500 samples of n = 1,000).** Simple random sampling estimates the >50K rate with SD
  0.0133 and the female share with SD 0.0147. Proportional stratified sampling on income × sex fixes both exactly (SD 0)
  *by construction*. On variables **not** used for stratification the gain is modest: SD ratio 0.98 for mean age and 0.84
  for the married share, because marital status is correlated with income. Stratification pays off for the variables we
  stratify on and those correlated with them.
* **Partitions.** Train 19,522 (60.0%), validation 6,507 (20.0%), test 6,508 (20.0%). The >50K rate is 0.2409 / 0.2410 /
  0.2409 and the female share 0.3308 / 0.3307 / 0.3308. Non-White share 0.145 / 0.144 / 0.149; missing occupation
  5.6% / 5.8% / 5.6%. Disjointness is asserted.
* **Representativeness.** The primary evidence is the standardized mean differences: all |SMD| ≤ 0.014, far below the
  conventional 0.1 threshold for a negligible difference. As a secondary check, no χ²/KS test rejects at α = 0.05 (χ² p-values:
  race 0.11, marital status 0.91, workclass 0.85, education 0.36, relationship 0.89; KS: age 0.37, hours 0.25, education_num
  0.55). Non-rejection is expected for a random split and is not proof of equivalence. The KS p-value of 1.0 for capital_gain
  reflects ties (92% zeros).

@@explore
* **Target.** 24.1% earn >50K in training. A majority-class rule is 75.9% accurate, so PR-AUC, F1 and balanced
  accuracy are needed.
* **Skew and zeros.** `capital_gain` has skewness 11.96 with 91.6% zeros; `capital_loss` 4.64 with 95.3% zeros. `fnlwgt`
  1.46. Age, education_num and hours are close to symmetric.
* **Missingness is structured, not random.** workclass is missing for 1,099 training rows and occupation for 1,102, and
  **all 1,099 rows missing workclass also miss occupation**. The 3 extra rows are `Never-worked`. People with missing
  occupation earn >50K far less often (10.3% vs 24.9%). Missingness is informative, so it is kept as its own category.
* **Anomalies.** 95 rows have `capital_gain = 99999` (a top-code), and **all of them** earn >50K. 52 rows report 99 hours per
  week (also a likely cap). Max age 90.
* **Redundancy.** `education` and `education_num` map exactly 1:1 (each level has exactly one code and vice versa).
* **Relationship encodes sex.** `Husband` is 7,898 men and 0 women; `Wife` is 938 women and 1 man. This explains the proxy
  result in Assess.
* **Importance screen (mutual information).** relationship 0.116, marital_status 0.109, capital_gain 0.084, age 0.065,
  education_num / education 0.064 (identical: redundant), occupation 0.064, hours 0.042, capital_loss 0.036, sex 0.026,
  fnlwgt 0.017, workclass 0.014, native_country 0.007, race 0.006.
* **Sensitive attributes.** >50K rate: men 30.6% vs women 10.9%. White 25.5%, Asian-Pac-Islander 28.0%, Black 12.7%,
  Amer-Indian-Eskimo 12.1%, Other 8.6%. Some race groups are small (173 and 175 in training).

@@model
* **132 configurations** (66 per feature set) were trained on train and scored on validation. This is the grid as widened in
  review cycle 1; boosting runs with `early_stopping=False`, so `max_iter` is the number of trees actually fitted.
* **Best per algorithm (validation PR-AUC).**

  | Algorithm | Full features | Unaware features |
  |---|---|---|
  | Gradient boosting | 0.8295 (lr 0.02, 800 trees, 15 leaves) | 0.8284 (lr 0.1, 200 trees, 15 leaves) |
  | Decision tree | 0.7773 (depth 16, leaf 50) | 0.7769 (same) |
  | Logistic regression | 0.7415 (C = 0.1) | 0.7397 (C = 0.1) |
  | Baseline | 0.2410 | 0.2410 |
* **Rule 1 → gradient boosting. Rule 2 → the unaware feature set**: removing sex and race costs 0.0011 validation PR-AUC
  (below the 0.01 tolerance). **Rule 3 → threshold 0.36** (F1-optimal on validation; the full model's would be 0.42).
* **Grid edges.** LR's C and the tree's depth/leaf are interior after widening. Both boosting optima lie on the learning-rate ×
  iterations ridge (small rate with many trees, or large rate with few), at the edge of the grid. The top-5 table shows how flat
  this ridge is, and a probe beyond the edge (lr 0.1–0.3 with 100–150 trees) found no better validation PR-AUC than 0.8284, so the
  remaining edge is not a practical concern.
* **Tree structure (printed).** The root split is `marital_group = Married`. Unmarried people are split next on log
  capital gain (> 3.31 *standardised* units, which converts back to a capital gain of about $7,200), married people on
  education_num (> 0.94 standardised units, i.e. education_num ≥ 13, bachelor level or higher). The tree sees standardised
  inputs because it shares the pipeline's preprocessing.
* **LR coefficients.** The largest positive are relationship = Wife (+1.32), marital_group = Married (+1.17),
  occupation = Exec-managerial (+0.77) and education_num (+0.73 per SD). The largest negative are relationship = Own-child (−0.92),
  Never-married (−0.84) and Farming-fishing (−0.80). With full one-hot coding and L2 regularisation these are not
  contrasts against a reference level. Only differences between levels of the same variable are interpretable.

@@assess
* **Test performance (6,508 records), selected model (GB, unaware, threshold 0.36).** Bootstrap CIs resample test rows for the
  fitted model (test-sample uncertainty only).

  | Metric | Value | 95% bootstrap CI |
  |---|---|---|
  | ROC-AUC | 0.928 | [0.921, 0.934] |
  | PR-AUC | 0.829 | [0.814, 0.845] |
  | Precision | 0.690 | [0.668, 0.712] |
  | Recall | 0.774 | [0.754, 0.795] |
  | F1 | 0.729 | [0.713, 0.746] |
  | Accuracy | 0.862 | [0.854, 0.870] |
  | Brier | 0.089 | — |
  | ECE (10 equal-width bins) | 0.005 | bootstrap [0.006, 0.016]* |

  \* The bootstrap interval lies above the point estimate because ECE is biased upward in small or resampled samples
  (each bin's noise adds a positive term). It indicates the size of the noise floor rather than a CI around 0.005.
* **Comparison.** Baseline: PR-AUC 0.241, F1 0. LR: PR-AUC 0.736. Tree: 0.784. Paired bootstrap ΔPR-AUC for the selected model:
  vs LR [+0.077, +0.107], vs tree [+0.036, +0.053]. **Vs the same algorithm with sex and race: [−0.003, +0.002]**, so no
  detectable ranking difference. At their own thresholds the unaware model has *higher* recall (Δ [+0.034, +0.055]) and *lower*
  accuracy (Δ [−0.015, −0.006]). F1 does not differ detectably (Δ [−0.012, +0.004]). These differences come mainly from the different
  validation thresholds (0.36 vs 0.42).
* **Sample adequacy (learning curve, 3 subsamples per size, same training regime).** LR is flat from about 4,000 rows (0.739–0.740,
  SD < 0.001). Boosting still improves slowly: 0.816 (7,809 rows) → 0.821 (11,713) → 0.825 (15,618) → 0.828 (19,522), with
  subsample SD about 0.002–0.003. More data would probably still help boosting slightly (about +0.003 PR-AUC per 4,000 rows at
  the end of the curve). The 60% training partition is therefore *adequate* for model comparison but not saturated.
* **Calibration and lift.** ECE: GB 0.005, tree 0.011, LR 0.013, baseline 0.000 (a constant equal to the base rate is calibrated by
  construction but useless). Brier: GB 0.089, tree 0.100, LR 0.107, baseline 0.183. Top-decile lift: GB 3.88×, tree 3.69×,
  LR 3.44×. The bottom four GB deciles contain almost no >50K earners (lift ≤ 0.10).
* **Importance (permutation, PR-AUC drop).** log capital gain 0.251, marital group 0.157, education 0.055, age 0.048, log capital
  loss 0.046, occupation 0.030, hours 0.024, relationship 0.010, workclass 0.005, native region 0.001.
* **Sex (Wilson 95% CIs).** Base rates are 30.6% (men) vs 11.0% (women). Selection rates are 34.4% [33.0, 35.8] vs 12.2% [10.9, 13.7], so
  the model reproduces the base-rate gap (selection gap 0.221; demographic parity ratio 0.36, far below the 0.8 rule of thumb).
  Error rates also differ:
  * TPR 0.784 [0.761, 0.805] vs 0.716 [0.655, 0.770]; point gap 0.068, bootstrap CI [0.012, 0.127]. High-earning women are missed more often;
  * FPR 0.150 vs 0.049 (gap 0.101, CI [0.085, 0.116]);
  * precision 0.698 vs 0.643;
  * within-group ROC-AUC is *higher* for women (0.945 vs 0.911).
* **Race.** White TPR 0.779 [0.756, 0.799], Black 0.667 [0.554, 0.763], Asian-Pac-Islander 0.740 [0.604, 0.841]. The Amer-Indian-Eskimo
  (8 positives, TPR CI [0.676, 1.000]) and Other (7 positives, [0.487, 0.974]) intervals are too wide to interpret. The
  all-groups equal-opportunity difference (0.333) comes from them. As a sensitivity view (chosen after seeing results)
  restricted to groups with ≥ 30 positives, it is 0.112.
* **Age (ordered bands).** TPR: 17–25 0.370 [0.215, 0.558] (27 positives); 26–35 0.650 [0.597, 0.700]; 36–45 0.834; 46–55 0.813; 56–65
  0.791; 66+ 0.733. The 26–35 band is missed clearly more often than the 36–55 bands, and the intervals do not overlap. The young band is
  worst but very uncertain. The ≥ 30-positives view drops it, which is why the per-group CIs, not that view, are the primary evidence.
* **Intersectional.** White men TPR 0.785; Black women 0.556 (18 positives); Asian-Pac-Islander women 0.143 (7 positives). These cells are
  small and descriptive only.
* **Proxy information is present.** The unaware features predict sex with ROC-AUC 0.935 (0.860 without `relationship`). Full vs
  unaware model: sex equal-opportunity difference 0.071 vs 0.068, demographic parity ratio 0.330 vs 0.356.
* **Removing proxies changes the gaps, in different directions (ablation, each variant re-fitted with its own validation threshold).**

  | Variant | Test PR-AUC | Selection gap | TPR men / women | TPR gap | FPR gap |
  |---|---|---|---|---|---|
  | Unaware (deployed) | 0.829 | 0.221 | 0.784 / 0.716 | 0.068 | 0.100 |
  | − relationship | 0.827 | 0.232 | 0.773 / 0.636 | **0.138** | 0.104 |
  | − relationship − marital_group | 0.762 | 0.143 | 0.705 / 0.589 | 0.116 | 0.020 |

  Paired bootstrap 95% CIs (500 test resamples, fitted models fixed) of the change vs the deployed model: without `relationship`,
  TPR gap +0.026 to +0.115 (a real widening; women's recall 0.716 → 0.636), selection gap +0.002 to +0.020, FPR gap −0.005 to +0.011.
  Without `relationship` and `marital_group`: selection gap −0.097 to −0.062 and FPR gap −0.100 to −0.063 (real narrowing), but
  TPR gap −0.023 to +0.117 (undetermined), at a cost of 0.067 PR-AUC. The variants use the deployed hyperparameters (not re-tuned).
  So proxy removal is a **trade-off, not a fix**: removing `relationship` alone hurts women's recall; removing both proxies buys
  selection and FPR parity with accuracy. Where the remaining disparity comes from (base rates, other attributes, their
  interaction) was not decomposed, so no causal attribution is made.
* **Mitigation experiment (per-sex thresholds chosen on validation: men 0.37, women 0.25, target TPR 0.772).** On test, the TPR gap
  moves from +0.068 to −0.014 and the FPR gap from 0.100 to 0.058. Overall F1 changes from 0.729 to 0.720, accuracy from 0.862 to 0.855.
  The selection-rate gap shrinks only to 0.174, and the precision gap *widens* from 0.055 to 0.167. Equalising one criterion
  moves the others, which is what the theory predicts when base rates differ.

@@findings
1. Census attributes predict >50K income well: test ROC-AUC 0.928 [0.921–0.934], PR-AUC 0.829 [0.814–0.845], F1 0.729, against a
   0.241 PR-AUC baseline. Gradient boosting beats logistic regression (ΔPR-AUC +0.08 to +0.11) and a single tree (+0.04 to +0.05)
   on this test partition.
2. The strongest signals are capital gains, marital status / relationship, education and age, consistently across mutual
   information, tree splits, LR coefficients and permutation importance.
3. Removing sex and race causes no detectable *ranking* loss (ΔPR-AUC CI [−0.003, +0.002]). At the chosen thresholds it trades
   accuracy for recall. It does not remove the sex disparities.
4. The deployed model selects men about three times as often as women (34% vs 12%), mirroring the 1994 base rates, and misses
   high-earning women more often (TPR gap 0.068, CI [0.012, 0.127]). Removing `relationship` widens the TPR gap; removing
   `relationship` and marital status narrows the selection and FPR gaps but costs 0.067 PR-AUC. Per-sex thresholds close the
   TPR gap at a cost of about 0.01 F1, but widen the precision gap. Every option tested trades one criterion for another.
5. The 60% training sample is adequate for comparing models. Boosting is still slightly improving at full size, so the reported
   performance is a mild underestimate of what more data would give.

@@conclusion
SEMMA's data-centred cycle answered the research question: **yes, with high accuracy**, using census attributes. Representative
stratified partitions were sampled and checked, the training data was explored, the findings were turned into explicit
modifications, the models were tuned on validation, and they were assessed on test. The Assess phase also showed that
"accurate" and "fair" are different questions. The model reproduces 1994 income inequality. Dropping protected attributes
or their obvious proxies does not fix that: each option tested (proxy removal, per-sex thresholds) trades one fairness
criterion, or accuracy, for another. The model is
therefore suitable for teaching and aggregate analysis, and **unsuitable for decisions about individuals** without legal review,
current data and an explicit choice of fairness criterion.

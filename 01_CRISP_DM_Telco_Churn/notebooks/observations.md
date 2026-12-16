@@p2
* **Imbalance.** 1,869 of 7,043 customers churned (26.5%). A model that always says
  "stay" is 73.5% accurate and useless, which confirms that accuracy cannot be the main metric.
* **Data quality.** No duplicate IDs and no explicit NaNs. 11 non-numeric `TotalCharges`, *all* with
  `tenure = 0` (structurally missing). Zero logical inconsistencies between service
  fields. `TotalCharges ≈ tenure × MonthlyCharges` (median ratio 1.000; 1st–99th percentile
  0.85–1.16).
* **Duplicate profiles.** 73 rows share their full attribute profile with at least one other row (33
  groups). In **18 groups the churn labels conflict**: identical inputs, different outcomes. This is a small
  amount of irreducible label noise.
* **Strongest associations (Cramér's V).** Contract 0.41, OnlineSecurity 0.35, TechSupport
  0.34, InternetService 0.32, PaymentMethod 0.30. For PhoneService (V = 0.01, p = 0.32) and gender
  (V = 0.009, p = 0.47) **no association was detected**. Failing to reject independence is not proof of
  no effect, but any effect is too small to matter here.
* **Churn rates.** Month-to-month 43% vs one-year 11% vs two-year 3%. Fiber optic 42%
  vs DSL 19%. Electronic check 45% vs 19% mailed check and 15–17% for the two automatic methods.
  No TechSupport 42% vs 15%. Senior citizens 42% vs 24%.
* **Tenure.** Median tenure is 10 months for churners vs 38 for stayers (Spearman ρ with churn
  −0.37). The contract × tenure heatmap shows the interaction: month-to-month
  customers in their first 6 months churn at **55%**, while two-year customers with ≤24 months
  churn at **0%**.
* **Hypotheses for modeling.** Contract, tenure, internet type and add-on protection
  services will dominate. Payment method may be partly confounded with contract type.

@@p4
* **Cross-validation (5-fold, training set).** PR-AUC: logistic regression 0.660 ± 0.019,
  random forest 0.663 ± 0.018, gradient boosting 0.664 ± 0.027, dummy 0.265. ROC-AUC is
  0.845–0.849 for the three real models.
* **Selection.** Gradient boosting has the highest mean (0.6644). It leads LR by 0.0048, which is within
  LR's fold SD (0.019), so the pre-declared parsimony rule selects **logistic regression**
  (C = 0.1, no class weighting).
* **Paired evidence (same folds).** Mean fold-wise PR-AUC differences vs LR: RF +0.0031, GB +0.0048.
  Nadeau–Bengio corrected t-tests give p = 0.37 (RF) and p = 0.52 (GB). **No significant difference
  was detected.** With only 5 folds the test has low power, so this supports "no evidence of a
  difference", not "equal performance".
* **Tuned hyperparameters.** LR C = 0.1. RF max_depth = None, min_samples_leaf = 20 (grid edge).
  GB learning_rate = 0.03 (grid edge), max_leaf_nodes = 15, l2 = 0.
* **Threshold.** On out-of-fold training predictions, expected profit peaks at **0.33** for LR
  (0.36 RF, 0.35 GB). At 0.33 the OOF precision is 0.563 and recall 0.734. The F1-optimal threshold is also
  0.33, and it coincides with the theoretical break-even of 1/3 from Phase 1.
* **LR contrasts (odds ratios).** Month-to-month vs two-year contract **3.38** (log-odds 1.22). One-year vs
  two-year 1.69. Fiber vs DSL 1.93. Electronic check vs credit card 1.51. No TechSupport vs TechSupport 1.46.
  All are adjusted for the other inputs. `TotalCharges` has a positive raw coefficient although it
  correlates negatively with churn on its own. This is a collinearity effect with tenure (ρ = 0.89).

@@p5
* **Held-out test (1,409 customers).** LR: ROC-AUC 0.841 [95% CI 0.818–0.862], PR-AUC 0.634
  [0.580–0.683]. At threshold 0.33: precision 0.537 [0.492–0.578], recall **0.717 [0.669–0.760]**,
  F1 0.614 (268 TP, 231 FP, 106 FN). RF: ROC 0.844 / PR 0.653. GB: ROC 0.848 / PR 0.660. Dummy: PR 0.265.
* **Model differences (paired bootstrap).** PR-AUC: GB − LR [+0.005, +0.049] (GB ranks slightly better
  on this test set), RF − LR [+0.000, +0.038] (borderline). **Profit: RF − LR [−$500, +$1,800], GB − LR
  [−$1,100, +$1,651]. Both intervals include 0**, so the business value of the three models cannot be
  told apart. GB's recall at its own threshold is *lower* than LR's (Δ [−0.084, −0.022]). Per protocol, no
  model is switched on test evidence.
* **Calibration.** Brier: LR 0.138, RF 0.136, GB 0.135, dummy 0.195. ECE (10 equal-width bins): LR 0.024,
  RF 0.024, GB 0.026, so calibration error is similar and small for all three. The constant-prior dummy is calibrated by
  construction (ECE 0.000) but useless: ECE measures *calibration*, not *usefulness*. The Brier score, which also rewards
  discrimination, and the decile table are the more informative evidence. LR's largest decile gap is decile 8 (mean predicted 0.469 vs observed 0.397). It is close to
  calibrated near the 0.33 threshold (decile 7: 0.341 vs 0.326). Calibration is good *locally* at the operating
  point, which is consistent with the profit-optimal threshold matching the 1/3 break-even.
* **Lift.** The top 10% of customers by LR score churn at 75.0% (lift 2.83×) and contain 28.1% of all churners.
* **Business value.** At the base assumptions the model policy contacts 499 customers and yields **+$15,250**
  [95% CI $11,599–$18,601]. Contacting everyone gives −$14,350, random targeting of 499 customers about −$5,200
  (mean of 200 draws), contacting nobody $0. In the 3×3 sensitivity grid the model is best in 8 of 9 scenarios.
  In the ninth ($100 cost, 15% success) the profit-optimal threshold (0.87) is above the highest test score (0.857),
  so the model contacts **nobody**. That is the correct decision when offers are expensive and rarely work.
* **Drivers.** Single-feature permutation importance with mean > 2 SD *of the permutation repeats*: tenure (0.194),
  Contract (0.044), TechSupport (0.014), OnlineSecurity (0.012). That SD reflects shuffle noise only, not test-sample
  uncertainty, so it is a screening rule, not a significance test. PaymentMethod (0.006 ± 0.007), gender and SeniorCitizen
  do not pass it. Correlated features share credit unpredictably, so grouped permutation (every feature in exactly one
  group) was also run: tenure & charges 0.138, services (phone, internet, add-ons) 0.096, Contract 0.047, PaperlessBilling
  0.010, PaymentMethod 0.005 ± 0.006, demographics 0.004.
* **Segments (defined independently, overlapping, all rows).** New fiber month-to-month (≤12 months): 916
  customers, **70.2%** churn. Month-to-month + electronic check: 1,850, 53.7%. Internet without security *and*
  without tech support: 2,553, 49.0%. Two-year contract: 1,695, 2.8%. All: 26.5%.
* **Conditional checks.** Within month-to-month contracts, electronic-check payers still churn at 53.7% vs
  31.6–34.1% for the other methods (also higher within one- and two-year contracts). The payment association is
  *not* explained by contract type alone. The model gets little extra signal from it once the other
  features are known. Among fiber month-to-month customers, churn is 60.7% without TechSupport and OnlineSecurity
  vs 28.0% with both.
* **Who is targeted.** 97.6% of targeted customers are month-to-month (vs 31.4% of non-targeted), 78.2% have
  fiber, 62.7% pay by electronic check, 87.2% lack TechSupport and 89.2% lack OnlineSecurity. Median tenure 9 months vs 46.
* **Allocation by group.** Gender: targeting rate 35.7% vs 35.2%, recall 0.715 vs 0.718, FPR 0.217 vs 0.229, precision 0.563 vs
  0.512, so error rates are similar. Senior citizens are targeted at 62.6% vs 30.3%, in line with their higher churn (44.1% vs
  23.3%). **But their error profile differs:** recall 0.837 vs 0.674 (an equal-opportunity gap of 0.16 *in seniors' favour*)
  and FPR 0.460 vs 0.191, so almost half of non-churning seniors also receive offers. For a retention *offer* (a benefit) this
  is low-harm, but it costs money and shows the model partly uses age as a churn proxy. The business should decide whether
  this is acceptable before production.

@@findings
1. Churn is predictable from account and service data: ROC-AUC 0.841 [0.818–0.862] and PR-AUC 0.634 on unseen
   customers, against a 0.27 random baseline. The top risk decile churns at 75%.
2. Tuned logistic regression, random forest and gradient boosting show no significant CV difference
   (corrected paired t-test p ≥ 0.37). On the test set boosting ranks slightly better, but the profit differences
   between models have CIs that include zero. The interpretable model is sufficient for this decision.
3. Churn is concentrated in **new, month-to-month, fiber-optic customers without protection services**
   (70% churn for new fiber month-to-month customers). Month-to-month vs two-year contracts has an adjusted odds
   ratio of 3.4.
4. Under the stated campaign economics, targeting at threshold 0.33 is profitable (+$15,250 on 1,409 test
   customers, CI $11.6k–$18.6k). Blanket or random campaigns lose money. Recall 0.717 meets the 0.70 target on
   its point estimate only (CI 0.669–0.760).
5. No association between gender and churn was detected (V = 0.009, p = 0.47), and offers are allocated
   almost equally by gender.

@@conclusion
The research question is answered **yes, within the limits of this dataset**. Following
CRISP-DM end to end, from explicit business assumptions, through leakage-aware preparation
and a pre-declared model-selection protocol, to a tested, deployable scorer, produced a churn model
that meets the success criteria defined in Phase 1. ROC-AUC 0.841 ≥ 0.80, PR-AUC 0.634 ≥ 0.53, a profitable
targeting policy, and recall 0.717 ≥ 0.70 (point estimate; the CI dips below the target). The model gives an
evidence-graded set of retention actions: contract migration and early-tenure onboarding (strongest evidence),
security/support bundles, autopay incentives (association only) and a fiber value review. The main open issues
are the assumed economics, the unknown causal effect of offers, and the impossibility of excluding exit-time
measurement leakage without timestamps. A randomised pilot on time-stamped data is the required next CRISP-DM iteration.

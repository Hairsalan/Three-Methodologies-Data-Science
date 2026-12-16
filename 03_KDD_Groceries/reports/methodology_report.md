# Discovering Purchasing Patterns with KDD: Methodology Report

*Project 3 of a three-methodology assignment. Every number below is printed by `notebooks/03_KDD_Groceries.ipynb`
(executed top to bottom, 0 errors; see `verification_log.md`). Section signs (§) refer to the notebook.*

## 1. Introduction and research question

**Research question:** *Can we discover meaningful purchasing patterns and associations between products in grocery
transactions?*

The KDD process (Fayyad, Piatetsky-Shapiro & Smyth, 1996) defines knowledge discovery as the non-trivial extraction of
**valid, novel, potentially useful and understandable** patterns, and places data mining as one step within it. This project
takes "valid" literally. Before any rule was mined, four criteria for calling a rule *knowledge* were declared:

| # | Criterion | Operationalisation |
|---|---|---|
| 1 | Support | the itemset occurs in ≥ 15 baskets |
| 2 | Interest | lift > 1 |
| 3 | Validity | co-occurrence exceeds a null model that keeps every basket's size and every item's frequency (curveball randomisation), Benjamini–Hochberg FDR ≤ 5% |
| 4 | Stability | lift > 1 within 2014 *and* within 2015 |

Criterion 3 was amended twice after the first run. The first amendment (decision statistic) could only make significance easier
to reach, and the second (year stratification) made it harder. The
amendments are reported where they happened (§5.2, §6.2) and in `critique_log.md`.

| KDD step | Notebook | Report |
|---|---|---|
| Domain understanding, target data set | Phase 1 Selection | §2 |
| Cleaning and preprocessing | Phase 2 Preprocessing | §3 |
| Data reduction and projection | Phase 3 Transformation | §4 |
| Task and algorithm choice; data mining | Phase 4 Data Mining | §5 |
| Interpretation, evaluation, consolidation | Phase 5 Interpretation/Evaluation; rule export and app | §6, §7 |

## 2. Phase 1: Selection

**Purpose.** Fix the goals and create the target data set.
**Subtasks.** 1.1 domain and goals · 1.2 inventory · 1.3 attribute and period selection · 1.4 unit of analysis · 1.5 holdout design.

* **Goals.** A grocery retailer wants co-purchase patterns for (a) product placement, (b) bundles and cross-promotion and (c)
  recommendation. Patterns are only useful if they are real and stable, which is why criteria 3–4 exist.
* **Inventory.**
  * 38,765 lines × 3 attributes, no missing values, 3,898 members, 167 item labels.
  * 728 dates from 2014-01-01 to 2015-12-30, all of which parse.
  * 18,277 lines in 2014 and 20,488 in 2015.
  * Monthly trips range from 539 to 711 (coefficient of variation 0.08; `k1_monthly_activity`).
* **Unit of analysis.** There is no transaction ID, so a basket is defined in two ways:
  * *transaction* = member + date (primary: what is bought together in one trip);
  * *customer* = member over two years (secondary: what the same people buy).
  Member + date may occasionally merge two trips on one day.
* **Holdout design.** 2014 is the discovery year and 2015 the replication year.
* **Completion criteria met:** goals and knowledge criteria stated; target data defined and justified; holdout fixed.
* **Limitations:** no prices, quantities, store or time-of-day attributes. The provenance of the Kaggle data is not documented.

## 3. Phase 2: Preprocessing

**Purpose.** Make the target data correct and consistent for basket construction.
**Subtasks.** 2.1 label checks · 2.2 near-duplicate labels · 2.3 duplicate lines · 2.4 anomalous baskets and members · 2.5 non-product labels.

| Check | Evidence | Decision |
|---|---|---|
| Whitespace and case | 440 lines with leading/trailing spaces; 2 labels with capitals; still 167 distinct labels after normalisation | Lower-case and strip |
| Near-duplicate labels | 36 shared-word groups reviewed manually (e.g. canned vs bottled beer, sausage vs organic sausage) | Distinct products; nothing merged |
| Exact duplicate lines | 759 (1.96%) in 707 member-days, concentrated on common items in proportion to their frequency | Removed: presence/absence baskets are identical either way |
| Missing or invalid values | 0 | Asserted |
| Anomalies | Largest trip 10 items (20 trips > 8); median 4 trips per member (max 11); 349 one-trip members | Kept (plausible) |
| Bags | `shopping bags`, `cling film/bags`, `bags` = 2.1% of lines | Kept and flagged; easy to filter in the explorer |

`preprocess()` returns {rows in 38,765; missing/invalid 0; duplicates removed 759; rows out 38,006}. A unit test checks it on
a small synthetic file (labels, dates, duplicates), and another checks these exact counts on the real file.

## 4. Phase 3: Transformation

**Purpose.** Project the lines into the representation the mining algorithm needs.
**Subtasks.** 3.1 baskets · 3.2 one-hot matrices · 3.3 verification · 3.4 distributions · 3.5 year matrices · 3.6 structural break check.

* **Baskets and matrices.**
  * Transaction level: 14,963 × 167 (mean 2.54 items, median 2, max 10, density 0.0152).
  * Customer level: 3,898 × 167 (mean 8.92, median 8, max 26, density 0.0534).
  * Row sums equal basket sizes, and the number of ones equals the number of distinct (basket, item) pairs (asserted).
* **Distributions.**
  * 19 items account for 50% of occurrences and 51 for 80%.
  * Top transaction supports: whole milk 15.8%, other vegetables 12.2%, rolls/buns 11.0%, soda 9.7%, yogurt 8.6%.
  * 205 trips contain a single item.
* **Year matrices.** They share one item index. 2014 has 7,981 trips (mean 2.26) and 2015 has 6,982 (mean 2.86).
* **Structural break (§3.6, added after the first run).**

  | | Each 2014 quarter | Each 2015 quarter |
  |---|---|---|
  | Mean basket size | 2.24–2.27 | 2.84–2.89 |
  | Share of trips with ≥ 5 items | 0.0–0.1% | 10.2–11.1% |

  Among the 68 items with at least 1% support, the median 2015/2014 support ratio is 1.08. But meat products jump: frankfurter
  ×7.5, sausage ×4.6, pork ×3.4, chicken ×3.3, ham ×3.0 (`k3_structural_break`). The change is a step at the year boundary,
  not a trend. Its cause (data capture, a store change, or how the published data was assembled) cannot be identified.
  It has two consequences:
  1. Pooled co-occurrence confounds association with year, so the null model is stratified (§6.2).
  2. The 2014 → 2015 replication compares structurally different years.

## 5. Phase 4: Data Mining

**Purpose.** Choose the task and algorithm, set parameters from evidence, and extract itemsets and rules.
**Subtasks.** 4.1 task/algorithm · 4.2 support sensitivity · 4.3 parameter decision · 4.4 frequent itemsets · 4.5 rules.

* **Task and algorithm.** The task is association-rule mining with **Apriori** (Agrawal & Srikant, 1994; `mlxtend`).
  FP-Growth would return identical itemsets; Apriori already runs in at most about 5 seconds here.
* **Rule measures.** Support P(A∪C), confidence P(C|A), lift P(C|A)/P(C), leverage P(A∪C) − P(A)P(C), and conviction
  (1 − P(C))/(1 − confidence) (Brin et al., 1997).
* **Sensitivity (`k4_support_sensitivity`).**
  * Transaction level: support 1% gives 5 frequent pairs and 0 rules with lift > 1; 0.5% gives 6 rules (max lift 1.12);
    0.1% gives 750 itemsets and 240 rules (max lift 2.18).
  * Customer level: 26 rules at 10% support and 2,704 at 2%, before any confidence filter.
* **Parameters (fixed before inspecting rules).**
  * Transaction level: support 0.001 (≥ 15 trips = criterion 1), no confidence filter, max 3 items.
  * Customer level: support 0.02 (≥ 78 customers), confidence ≥ 0.3, max 3 items.
* **Result.**
  * Transaction level: 750 itemsets (149 / 592 / **9 triples**) and 240 rules. Median lift 1.12; median confidence 0.042
    (max 0.256); max leverage 0.0009.
  * Customer level: 876 itemsets and 790 rules (median lift 1.20, median confidence 0.43). Whole milk is the consequent
    of 218 of them.
* **Pairwise lift among the 15 most frequent items** (`k4_top_items_lift_heatmap`). 94.3% of these pairs have lift < 1. With
  a median of two items per trip, popular items compete for basket slots. This size effect is what a null model must keep.

## 6. Phase 5: Interpretation and Evaluation

**Purpose.** Decide which mined patterns are knowledge.
**Subtasks.** 5.1 descriptive quality · 5.2 statistical validity · 5.3 temporal stability · 5.4 redundancy · 5.5 verdict · 5.6 interpretation.

### 6.1 Statistical validity: two null hypotheses

* **Fisher's exact test** (one-sided; Webb, 2007) treats baskets as exchangeable.
* **The curveball null model** (Strona et al., 2014; swap randomisation in the sense of Gionis et al., 2007) randomises the
  basket × item matrix while keeping every row sum (basket size) and every column sum (item frequency) exactly.
* For each rule, the itemset count is compared with its null distribution, giving:
  * the null mean and SD;
  * the null-adjusted lift (observed / null mean);
  * a Monte Carlo p-value, (1 + #{null ≥ obs}) / (B + 1);
  * a tail p-value, max(normal tail with continuity correction, Poisson(null mean) tail).
* BH FDR is applied per level (BH remains valid under positive dependence; Benjamini & Yekutieli, 2001).

| | Transaction | Customer |
|---|---|---|
| Rules tested | 240 | 790 |
| Fisher q < 0.05 | 0 | **618** |
| Null model (B = 1,999), Monte Carlo q < 0.05 | 0 | 0 |
| Null model, tail q < 0.05 (**criterion 3**) | **0** (smallest q 0.066) | **0** (smallest q 0.23) |
| Sensitivity: normal tail alone, q < 0.05 | 32 | 15 |
| Pooled (not year-stratified) null, tail q < 0.05 | 22 | n/a |
| Median expected count: independence / null model / observed | 17.3 / 14.2 / 20.5 | 92.8 / 107.1 / 110.5 |

**Interpretation.**
* At customer level the null model expects *more* co-occurrence than independence does, because a large basket contains
  many items by size alone. Fisher's 618 "discoveries" are therefore basket-size artefacts (`k5_observed_vs_expected`).
* At trip level, small baskets make co-occurrence *rarer* than under independence. Some rules then look better against the
  null model than against independence, but none reaches FDR significance.

### 6.2 Amendments to criterion 3 (transparency)

1. **Resolution.** The first run used Monte Carlo p-values with B = 499 as the test statistic. Their floor of 0.002 makes BH
   significance over 240–790 rules almost unreachable, so "0 valid rules" would have been an artefact of B.
   * Change: B was raised to 1,999 and the tail p-value was added as the decision statistic.
   * Check, resolvable range (0.02 < p_MC < 0.5): the tail p tracks the Monte Carlo p (log-correlation 0.993 / 0.975,
     median ratio 1.08 / 1.20).
   * Check, **decisive range** (p_MC ≤ 0.01; added after review cycle 1):
     * Transaction level: tail p ≈ Monte Carlo p (median ratio about 1.0), while the normal tail is anti-conservative (about 0.4).
     * Customer level: the null variance is well below the mean (variance/mean 0.71), so the Poisson part makes the tail p
       about 3× too large, and the normal tail tracks the Monte Carlo p (about 0.8).
   * Monte Carlo q (B = 1,999, BH): 0 / 0 rules, smallest q 0.060 / 0.066. Six customer rules sit at the floor, so this test
     is resolution-limited. It is consistent with the verdict but does not confirm a null.
   * Consequence: the amended decision statistic (conservative tail p) is kept, but the **customer-level verdict is inconclusive**. Under the normal
     tail 15 customer rules (7 itemsets) would pass, and 13 of them also meet criterion 4, e.g. {rolls/buns, yogurt} →
     {sausage} (139 customers, lift 1.55, normal q 0.026). They are reported as exploratory. Most involve sausage (×4.6 in
     2015), and customer baskets cannot be year-stratified, so a year effect remains a plausible alternative explanation.
   * BH over unique itemsets (110 / 547) instead of rules changes nothing: smallest tail q 0.061 / 0.40, Monte Carlo
     q 0.073 / 0.091.
2. **Year stratification.** After the first evaluation, all 22 trips with the top-lift itemset {sausage, whole milk, yogurt}
   turned out to be in 2015. This led to the structural-break analysis (§4).
   * Change: the transaction-level null model is now randomised within each year, so the null also keeps each item's
     frequency per year. A year-adjusted lift, observed / Σ_y n_y·supp_y(A)·supp_y(C), is reported.
   * Effect: 22 rules passed under the pooled null and 0 pass under the stratified one. For the sausage triple, the pooled
     q is 0.001 and the stratified q 0.071, and the lift falls from 1.62–2.18 to a year-adjusted 1.37–1.76.
   * Check: a unit test confirms on synthetic data that a pure period effect fools the pooled null but not the stratified one.

Neither amendment was chosen to produce a particular outcome. The first could only make significance easier to reach, the
second harder, and both are reported with the alternative results.

### 6.3 Temporal stability

* **Rules mined on 2014 and re-measured on 2015** (`k5_temporal_stability`).
  * Transaction level: 30 of 78 rules (38.5%) keep lift > 1. Spearman ρ between the years is 0.17, and the median lift
    falls from 1.20 to 0.93. This regression to the mean is what noise would produce.
  * Customer level (customer-year baskets): 5 of 5 rules keep lift > 1. ρ 0.60 on 5 rules is uninformative.
  * The 2014-only mining uses support 0.001 of 7,981 trips (at least 8 trips), a looser floor than criterion 1.
* **Full-period rules with lift > 1 in both years.** Transaction level: 52 of 240, fewer than the ~60 expected if each
  year's lift were a coin flip around 1. This reference is only a heuristic: it ignores the basket-size effect. The two
  best candidates do replicate individually (1.66 / 1.32 and 1.35 / 1.42). Customer level: 629 of 790.

### 6.4 Redundancy and verdict

Pruning (dropping a rule if a rule with a subset antecedent and the same consequent has at least the same confidence) removes
0 of 240 transaction rules and 54 of 790 customer rules.

| | Transaction | Customer |
|---|---|---|
| Candidates (criteria 1–2) | 240 | 790 |
| Criterion 3 | 0 | 0 |
| Criterion 4 | 52 | 629 |
| **Validated (all four)** | **0** | **0** |

The closest candidates, by the stratified null, are:
* {napkins} ↔ {pastry}: 26 trips, lift 1.52, null-adjusted lift 2.04, q 0.066, lift 1.66 in 2014 and 1.32 in 2015;
* {brown bread} ↔ {canned beer}: 36 trips, lift 1.36, q 0.066, lift 1.35 and 1.42.

### 6.5 Interpretation and business recommendations
1. Do not change placement or bundles on the basis of these rules. The strongest candidates rest on ≤ 0.3% of trips, have
   confidence below 0.26, and none passes the criteria.
2. Test the two closest candidates as hypotheses, for example adjacent placement or a coupon with a control period.
3. Customer-level rules mostly restate popularity. For example, 53% of yogurt buyers buy whole milk, but 46% of all customers
   do (lift 1.16; Fisher q < 0.001; null-model Monte Carlo q 0.15, tail q 0.48). Popularity-based suggestions are the natural
   baseline; these rules were not evaluated against it.
4. Explain the 2014/2015 break before further analysis.
5. Collect transaction IDs, quantities, prices and product categories.

## 7. Using the knowledge (consolidation)

* **Exports.** The rule sets, with every evaluation column, go to `models/rules_*.csv`, plus `rules_metadata.json`. A reload
  check is asserted.
* **Explorer.** The Streamlit app `app/rule_explorer.py` shows every rule next to its evidence: null-model q, year-adjusted
  lift and per-year lifts, with a *validated* filter. It also offers basket suggestions and a method tab. It is verified
  locally (AppTest, live server check, screenshot) and is **not** publicly deployed.

## 8. Findings and conclusion

1. The data forms 14,963 small trips (2.5 items) and 3,898 customer histories. Item frequencies are highly skewed.
2. A step change at the year boundary (basket size, meat products) confounds pooled association analysis. Accounting for it
   removed every rule that had passed under the pooled null.
3. Apriori finds 240 trip-level and 790 customer-level candidate rules, with modest lift and low confidence.
4. **No rule meets the pre-declared validity and stability criteria.** The textbook test would have reported 618
   customer-level discoveries. At trip level the negative result is well supported. At customer level it is inconclusive:
   the amended tail statistic is conservative there, and 15 rules would pass with the better-calibrated normal tail.
   These are exploratory and possibly confounded by year.
5. **Answer to the research question:** at the standard of evidence declared in advance, **no purchasing association was
   established**. Non-rejection is not proof of absence, and several associations are borderline. At trip level, the easy-to-mine
   patterns do not survive a null model that accounts for basket size, item popularity and year. At customer level, the evidence is inconclusive. The process still produced useful
   knowledge: what not to act on, why the naive approach would mislead, and what data is needed.

## 9. Limitations (overall)

* The transaction proxy (member + date) is not a real receipt. Items are uncategorised, and there are no quantities or prices.
* The tail p-value is an approximation. It is conservative about 3× at customer level, which makes that level inconclusive.
  A run with B ≈ 10⁴–10⁵, or a customer-level null stratified by year, would resolve the borderline rules. This was not run.
* The curveball chain's mixing (5 trades per basket) was not diagnosed separately, and the pooled comparison uses B = 499.
* The curveball null keeps basket sizes and item frequencies (per year), but not other structure such as a customer's
  repeated habits across trips. Adding such structure would probably raise the null's
  expected co-occurrence and make rules look less surprising, but this was not tested.
* Customer baskets span both years and cannot be stratified by year.
* Two years is a short window, and the break between them limits what "stability" can show.
* The analysis is single-store and single-dataset, and the data's provenance is undocumented.

## References
1. Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996). From data mining to knowledge discovery in databases. *AI Magazine*, 17(3), 37–54.
2. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proc. VLDB*, 487–499.
3. Brin, S., Motwani, R., Ullman, J. D., & Tsur, S. (1997). Dynamic itemset counting and implication rules for market basket data. *Proc. SIGMOD*.
4. Webb, G. I. (2007). Discovering significant patterns. *Machine Learning*, 68(1), 1–33.
5. Gionis, A., Mannila, H., Mielikäinen, T., & Tsaparas, P. (2007). Assessing data mining results via swap randomization. *ACM TKDD*, 1(3).
6. Strona, G., Nappo, D., Boccacci, F., Fattorini, S., & San-Miguel-Ayanz, J. (2014). A fast and unbiased procedure to randomize ecological binary matrices with fixed row and column totals. *Nature Communications*, 5, 4114.
7. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *J. R. Stat. Soc. B*, 57(1), 289–300.
8. Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Ann. Statist.*, 29(4), 1165–1188.
9. Raschka, S. (2018). MLxtend. *JOSS*, 3(24), 638.
10. Groceries dataset, Kaggle (`heeraldedhia/groceries-dataset`).

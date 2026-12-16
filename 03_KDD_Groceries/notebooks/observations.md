@@selection
* **Inventory.** 38,765 item lines × 3 attributes (`Member_number`, `Date`, `itemDescription`), no missing values,
  3,898 members, 167 distinct item labels, 728 distinct dates from 2014-01-01 to 2015-12-30, and no unparseable dates.
  Lines per year: 18,277 in 2014 and 20,488 in 2015.
* **Activity is even over time.** Monthly shopping trips range from 539 to 711 (coefficient of variation 0.08), with no
  gaps or spikes in the monthly figure. This was taken as support for a year-based holdout. Phase 3 (3.6) later showed that
  the trip *count* is even but the trip *content* is not: basket sizes and item mix change at the year boundary.
* **Decisions.** All three attributes and the full period are selected. The transaction (member + date) is the primary
  basket and the customer the secondary basket. 2014 is the discovery year and 2015 the replication year.
* **Completion criteria.** ✔ Goals and knowledge criteria stated before mining. ✔ Target data set (attributes, period,
  unit of analysis) defined and justified. ✔ Holdout design fixed.

@@preprocessing
* **Label quality.** 440 lines have leading or trailing spaces, and two labels contain upper-case letters
  (`Instant food products`, `UHT-milk`). Lower-casing and stripping leaves the number of distinct labels unchanged at 167, so no
  two spellings of one product exist. The labels that share a word (e.g. `canned beer` / `bottled beer`, `sausage` /
  `organic sausage`, the five "specialty" items) were reviewed manually. They are different products, so nothing was merged.
* **Duplicates.** 759 lines (1.96%) are exact repeats of member, date and item, spread over 707 member-days. They are
  concentrated on the most common items (whole milk 139, other vegetables 71, rolls/buns 70), roughly in proportion to how
  common those items are. They are most likely repeated purchases of the same product (a quantity of 2) or double entries.
  Both readings give the same basket, because a basket records presence and not quantity, so the duplicates were removed.
  `preprocess()` reports 38,765 rows in, 0 missing or invalid, 759 duplicates removed, and **38,006 rows out**, and its
  assertions confirm that no missing values or duplicates remain.
* **Anomalies.** The largest trip has 10 distinct items, and only 20 trips have more than 8. Members have a median of
  4 trips (maximum 11), and 349 members have a single trip. None of this is implausible, so no trips or members were removed.
* **Non-product labels.** `shopping bags`, `cling film/bags` and `bags` make up 2.1% of lines. They were kept because a bag
  purchase is a real basket event, and it is easy to filter them out in the explorer. Rules involving them should be read
  with this in mind.
* **Completion criteria.** ✔ Missing values, invalid dates and duplicates checked, with counts reported. ✔ Labels normalised and
  reviewed. ✔ Anomalies examined and decisions recorded.

@@transformation
* **Baskets.**
  * Transaction level: **14,963 trips** × 167 items, mean 2.54 distinct items (median 2, maximum 10), matrix density 0.0152.
  * Customer level: **3,898 customers**, mean 8.92 items (median 8, maximum 26), density 0.0534.
  * The consistency checks passed: row sums equal basket sizes, and the number of ones equals the number of distinct
    (basket, item) pairs.
* **Skewed item distribution.** 19 of 167 items account for half of all item occurrences, and 51 for 80%. The top items by
  transaction support are whole milk (15.8%), other vegetables (12.2%), rolls/buns (11.0%), soda (9.7%) and yogurt (8.6%).
  205 trips contain a single item.
* **Holdout matrices.**
  * 2014: 7,981 trips, mean size 2.26.
  * 2015: 6,982 trips, mean size 2.86.
  * Customer-year baskets: 3,443 (mean 5.03) and 3,314 (mean 5.72).
* **Structural break (3.6).**
  * Mean basket size is about **2.26 in every 2014 quarter and about 2.86 in every 2015 quarter** (2.24–2.27 vs 2.84–2.89).
  * Trips with at least 5 items: 0–0.1% of trips in each 2014 quarter, but 10–11% in each 2015 quarter.
  * Among the 68 items with at least 1% support, most change little (median 2015/2014 ratio 1.08). But meat products jump
    sharply: frankfurter ×7.5, sausage ×4.6, pork ×3.4, chicken ×3.3, ham ×3.0. Citrus fruit rises ×2.3.
  * The change is abrupt at the year boundary and flat within each year, so it is not a trend. It looks like a difference in how
    the two years were recorded or assembled, though the data cannot tell. Two consequences follow:
    1. Any pooled association between two items that both became more common in 2015 may be a year effect. Phase 5
       therefore randomises within year.
    2. The 2014 → 2015 replication test compares two differently structured years, which makes it a demanding test.
* **Completion criteria.** ✔ Baskets built and verified at both levels. ✔ One-hot matrices consistent with the source lines.
  ✔ Distributions documented. ✔ Year matrices share the same item columns. ✔ The structural break is documented and acted on.

@@mining
* **Sensitivity (4.2).**
  * Transaction level: at 1% support only 5 pairs are frequent and no rule has lift > 1. At 0.5% there are 6 such rules
    (max lift 1.12). At 0.1% (≥ 15 trips) there are 750 itemsets and 240 rules (max lift 2.18). Below that, rules
    rest on fewer than 15 trips.
  * Customer level: the number of rules grows from 26 (10% support) to 2,704 (2%) before the confidence filter.
  * Every run takes at most about 5 seconds. Apriori is fast enough here, so no faster algorithm is needed.
* **Frequent itemsets and rules (4.4–4.5).**
  * Transaction level: 750 itemsets (149 singletons, 592 pairs, **only 9 triples**) and 240 rules with lift > 1.
  * Customer level (support 2%, confidence 0.3): 876 itemsets (87 / 499 / 290) and 790 rules.
* **Rule quality is modest.**
  * Transaction rules have median lift 1.12 and median confidence 0.042. The highest confidence is 0.256
    ({sausage, yogurt} → {whole milk}, 22 trips), and the highest leverage is 0.0009.
  * The top rule by lift, {sausage} ↔ {whole milk, yogurt} (lift 2.18), rests on 22 of 14,963 trips.
  * Customer rules have higher confidence (median 0.43, max 0.66), but much of it simply reflects popular consequents:
    whole milk is the consequent of 218 of the 790 rules.
* **Most frequent pairs are negatively associated.** Among the 15 most frequent items, 94.3% of pairs have lift < 1 (heatmap).
  With a median of 2 items per trip, two popular items compete for the few slots in a basket. This is a basket-size effect,
  not substitution, and it is why basket sizes must be kept in the null model.
* **Completion criteria.** ✔ Algorithm and parameters chosen from evidence (sensitivity table). ✔ Itemsets and rules mined
  at both levels. ✔ Support, confidence, lift, leverage and conviction reported.

@@evaluation
* **Fisher's test shows why a realistic null is needed.**
  * Customer level: Fisher's exact test declares **618 of 790 rules significant** after FDR.
  * Under the curveball null (which keeps basket sizes and item frequencies), no rule passes the (amended) tail-p criterion
    (smallest q 0.23), and the Monte Carlo q stays above 0.05 (smallest 0.066).
  * The observed-vs-expected figure shows the cause. At customer level the null model expects *more* co-occurrence than
    independence (median 107 vs 93 baskets), because large baskets contain many items by size alone. Most of Fisher's
    618 "discoveries" are a basket-size effect.
  * Transaction level: Fisher finds 18 rules with p < 0.05 but none after FDR.
* **Resolution and calibration of the p-values (transaction / customer).**
  * The Monte Carlo p-value with B = 1,999 has a floor of 0.0005. Its BH result is 0 / 0 rules (smallest q 0.060 / 0.066). At
    customer level 6 rules sit at the floor, so this test is resolution-limited: its non-rejection is *consistent with* the
    verdict but does not confirm a null.
  * In the resolvable range (0.02 < p_MC < 0.5) the conservative tail p tracks the Monte Carlo p: log-correlation
    0.993 / 0.975, median ratio 1.08 / 1.20.
  * In the **decisive range** (p_MC ≤ 0.01) the two levels differ:
    * Transaction level: tail p ≈ Monte Carlo p (median ratio about 1.0), while the normal tail is anti-conservative (about 0.4).
      The negative transaction verdict is therefore well supported.
    * Customer level: the null variance is well below the mean (median variance/mean 0.71), so the Poisson part inflates the
      tail p about 3×. There the normal tail tracks the Monte Carlo p (ratio about 0.8).
  * Under the normal tail, 15 customer rules (7 itemsets) would pass FDR, and 13 of them also have lift > 1 in both years
    (e.g. {rolls/buns, yogurt} → {sausage}: 139 customers, lift 1.55, normal q 0.026, Monte Carlo p at the floor;
    {cat food} → {other vegetables}: lift 1.46).
  * The amended decision statistic (the conservative tail p, fixed at amendment (a) before the normal-tail comparison) is kept, so these are **not** validated. But the customer-level result is **inconclusive**,
    not evidence of absence. These rules are exploratory candidates. Most involve sausage (×4.6 in 2015), and customer
    baskets cannot be year-stratified, so a year effect is a plausible alternative explanation.
  * BH over unique itemsets (110 / 547) instead of rules gives the same picture: smallest tail q 0.061 / 0.40, smallest
    Monte Carlo q 0.073 / 0.091.
* **Year stratification matters.**
  * With the pooled (unstratified) null, 22 transaction rules (11 itemsets) passed FDR.
  * With randomisation within year, **none** pass; the smallest q is 0.066.
  * The {sausage, whole milk, yogurt} rules are an example. All 22 of their trips are in 2015, and their pooled q was 0.001.
    Their year-adjusted lift is 1.37–1.76 rather than 1.62–2.18, and their stratified q is 0.071.
  * The strongest candidates under the stratified null are {napkins} ↔ {pastry} (26 trips, lift 1.52, null-adjusted lift
    2.04) and {brown bread} ↔ {canned beer} (36 trips, lift 1.36). Both have q = 0.066, just short of the bar.
* **Little temporal replication at transaction level.**
  * Of the 78 rules mined on 2014 alone (support 0.001 = at least 8 trips in 2014, a looser floor than criterion 1), only 30
    (38.5%) keep lift > 1 in 2015. The two years' lifts barely correlate (Spearman ρ 0.17), and the median lift falls from 1.20
    to 0.93, a pattern consistent with regression to the mean.
  * Of the 240 full-period rules, 52 have lift > 1 in both years. A rough coin-flip reference would be ~60; it ignores basket-size
    effects and is only a heuristic.
  * The two best transaction candidates do replicate individually: napkins/pastry lift 1.66 / 1.32, brown bread/canned beer
    1.35 / 1.42.
  * Customer level: 629 of 790 rules have lift > 1 in both customer-year baskets. ρ 0.60 rests on only 5 rules mined on 2014
    and is uninformative.
* **Verdict against the pre-declared criteria.** Criterion 1 is met by 240 / 790 rules and criterion 2 by all of them.
  Criterion 3 is met by 0 / 0 rules and criterion 4 by 52 / 629. **No rule meets all four, so no rule is reported as
  validated knowledge.** At transaction level this is a well-supported negative result. At customer level it is inconclusive
  (see the calibration above). Redundancy pruning removes 0 transaction and 54 customer rules.

@@recommendations
Because no rule passed the validity and stability criteria, the recommendations are about **what the retailer can
and cannot do with this data**. They do not prescribe a placement plan.

1. **Do not rearrange shelves or launch bundles on the basis of these rules.** The strongest trip-level candidates rest on
   16–44 trips out of 14,963 (≤ 0.3%), have confidences below 0.26, and none survives a size- and year-aware null model with FDR
   control. Acting on them would probably mean acting on noise.
2. **Treat the strongest candidates as hypotheses for a cheap experiment.** {napkins} ↔ {pastry} (q 0.066, null-adjusted
   lift 2.0) and {brown bread} ↔ {canned beer} (q 0.066, lift > 1.3 in both years) come closest. A time-limited
   adjacent-placement or coupon test with a control period is the right way to learn whether they matter. More data
   would not settle it.
3. **Customer-level "rules" describe popular products, not affinities.** A statement such as "53% of yogurt buyers also buy
   whole milk" is true but says little. 46% of all customers buy whole milk anyway (lift 1.16). Against the size-aware null
   the remaining excess is not significant (Monte Carlo q 0.15, tail q 0.48), although Fisher's q is below 0.001.
   For recommendation, popularity-based suggestions are the natural baseline. These rules were **not evaluated** against it.
   The 13 borderline customer-level rules (e.g. {rolls/buns, yogurt} → {sausage}, {cat food} → {other vegetables}) are candidates
   for such a comparison.
4. **Investigate the 2014/2015 break before any further analysis.** Larger baskets and a 3–7× rise in meat products at the
   year boundary point to a change in data capture (or in the store). Until it is explained, pooling the two years can
   create spurious associations.
5. **Collect what would make basket analysis informative:** a real transaction ID, quantities and prices (to value a rule),
   and product categories (patterns between categories are likelier to reach the counts needed for validation).

The rule explorer (app) supports this use. It shows every candidate together with its null-model q-value, year-adjusted lift
and per-year lifts, so that a user can see why a rule is *not* validated.

@@findings
1. **Data.** The 38,765 lines (38,006 after removing 759 exact duplicates) form 14,963 trips of 2.5 items on average, and
   3,898 customer histories of 8.9 items. Item frequency is highly skewed: 19 items make up half of all occurrences.
2. **Structural break.** Basket size (2.26 → 2.86) and the item mix (meat products ×2–7) change abruptly at the 2014/2015
   boundary and are flat within each year. A pooled analysis confounds association with year. Accounting for this changed
   the result: 22 rules passed under the pooled null model, and none passed when randomisation was done within year.
3. **Mining.** At ≥ 15 trips, Apriori finds 240 trip-level rules with lift > 1 (median lift 1.12, maximum confidence
   0.26), and 790 customer-level rules at support 2% and confidence 0.3.
4. **Evaluation.**
   * No rule meets the pre-declared validity and stability criteria at either level.
   * The textbook test (Fisher) would have declared 618 customer-level rules significant. Against a null model that keeps
     basket sizes, none passes the (amended) tail-p criterion.
   * Transaction level: the negative result is well supported (the tail p matches the Monte Carlo p in the decisive range).
     The best candidates reach q 0.066. As a group, rules mined on 2014 replicate poorly in 2015 (ρ 0.17), although the two
     best candidates themselves keep lift > 1 in both years.
   * Customer level: the result is **inconclusive**. The amended tail p is about 3× conservative there. With the
     better-calibrated normal tail, 15 rules (7 itemsets) would pass, but a year effect cannot be ruled out because customer
     baskets span both years.
   * The borderline rules ({napkins} ↔ {pastry}, {brown bread} ↔ {canned beer}, q 0.066; the customer-level sausage/yogurt/rolls
     rules) are **exploratory findings**, not statistically significant discoveries.
5. **Answer to the research question.** At the standard of evidence declared in advance, **no purchasing association
   was established**. Non-rejection is not proof of absence: several associations are borderline (trip level q 0.061–0.07;
   customer level see above). At trip level, the easy-to-mine patterns (lift ≈ 1–2 at low support) do not survive a null model
   that accounts for basket size, item popularity and year. At customer level, the evidence is inconclusive.

@@conclusion
The KDD process was carried out in full:
* Selection defined the target data and pre-declared what would count as knowledge.
* Preprocessing removed 759 duplicate lines and verified the labels.
* Transformation built verified basket matrices at two levels and uncovered a structural break between the years.
* Data mining extracted 240 trip-level and 790 customer-level rules with Apriori.
* Interpretation/Evaluation tested them against size- and year-aware null models with FDR control and against a temporal holdout.

The honest result is negative: **no association rule was validated**. At trip level that is well supported; at customer level
it is inconclusive, with borderline candidates. That is still a knowledge-discovery
outcome. It prevents decisions based on noise, shows that the naive significance test would have produced hundreds of false
"discoveries", and identifies what the retailer needs to collect (transaction IDs, quantities, categories) and explain (the
2015 break) before basket analysis can be useful. The exported rules and the explorer app keep every candidate visible with
the evidence against it, which is how the knowledge is consolidated (KDD's final step).

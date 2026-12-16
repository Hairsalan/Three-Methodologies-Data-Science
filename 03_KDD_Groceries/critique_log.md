# Critique Log: KDD Groceries

**Process.** Each review was done by a separate reviewer agent started in a *fresh context*, with no access to the
author's conversation. It used the assignment's reviewer persona: a demanding methodological expert who rejects
generic explanations and unsupported claims. The reviewer worked read-only. It inspected the executed notebook
outputs, the source code and every report, and recomputed statistics from the raw data and exported rules to verify the
claims. The persona exists only for the reviewing exercise. No reviewer credentials are claimed in the reports.

**Pre-review self-check (author).** Before cycle 1, the first executed results were examined critically. This found and
corrected the following:
1. **Empty rule sets crashed the pipeline.** `mine_rules` returned an object-dtype frame when no rule passed the filters, and
   the sensitivity loop failed. It now returns an empty frame with typed columns, and a test covers this.
2. **The permutation test could not succeed (resolution floor).** With B = 499 the smallest Monte Carlo p-value is 0.002, so BH
   over 240–790 rules could not reach q < 0.05 unless many rules tied at that floor. The first run's "no rule is valid" was
   therefore produced by the choice of B.
   * Fix: B was raised to 1,999 and a tail p-value from the null distribution (conservative max of a normal and a Poisson
     tail) was added as the decision statistic.
   * Evidence: a calibration table against the Monte Carlo p-values in the resolvable range, a normal-only sensitivity row,
     and a unit test.
3. **Structural break at the year boundary.** The top-lift itemset {sausage, whole milk, yogurt} turned out to occur only in
   2015. Investigation showed that mean basket size steps from about 2.26 (each 2014 quarter) to about 2.86 (each 2015 quarter),
   and that meat products become 3–7× more frequent. A pooled null model counts "both items more frequent in 2015" as
   association.
   * Fix: §3.6 documents the break. The transaction-level null model is randomised within year, a year-adjusted lift is
     reported, and the pooled result is kept for comparison.
   * Effect: 22 → 0 rules pass criterion 3. A unit test shows on synthetic data that a period effect fools the pooled null but
     not the stratified one.
4. **A naive permutation null was rejected earlier.** Shuffling the item column across lines does not keep basket sizes. In
   exploration it gave 154 "significant" transaction rules, so it was replaced by the curveball algorithm.
5. **Unverified example in the draft observations.** A placeholder claim ("70% of yogurt buyers also buy whole milk") was
   replaced with the computed values: confidence 0.53, base rate 0.46, lift 1.16, null q 0.48. A sentence about "published
   analyses of this dataset" was removed because it was not checked.
6. **Criterion 4 wording.** The introduction said "a rule mined on 2014 must still show lift > 1 in 2015", but the
   implemented criterion is lift > 1 in each year. The text was aligned with the code, and the 2014-only re-mining is
   described as an additional analysis.

Points 2 and 3 change criterion 3 after results had been seen. Both are reported in the notebook (§5.2 problems 3 and 6),
in the methodology report (§6.2) and in the README, with the alternative results. The first amendment could only make
significance easier to reach; the second made it harder.

---

## Review cycle 1

**Verdict: MAJOR REVISION (text changes only; no new experiment required).**

The reviewer recomputed the following from the raw CSV and the exported rules, and all matched:
- preprocessing (38,765 → 38,006 lines, 759 duplicates);
- baskets (14,963 / 3,898);
- the structural break (2.258 vs 2.862 mean size, sausage ×4.59, all 22 triple trips in 2015);
- the Fisher p of the top rule (4.54×10⁻⁴);
- BH (against `scipy.stats.false_discovery_control`), the tail p-values and the criterion flags.

21 tests passed. The transaction-level negative result was judged sound. The customer-level negative result was not, as
written.

| ID | Sev. | Reviewer finding (summary) | Change implemented | Evidence after revision |
|---|---|---|---|---|
| C1-K5-01 | **major** | At customer level the null variance is well below its mean, so the conservative tail p (max of normal and Poisson) is about 3× too large in the decisive range (p_MC ≤ 0.01); the normal tail tracks the Monte Carlo p there. Example: {sausage, yogurt} had 0 of 1,999 null draws ≥ observed but tail p 0.0098. The normal tail would pass 15 rules, 13 of them also stable. | Verified with my own computation (15 rules / **7** itemsets, not 6; 13 also meet criterion 4). Pre-specified statistic kept; **customer-level verdict restated as inconclusive** in the notebook, observations, README, report, article and demo script; exploratory list printed in §5.2 with the year-confounding caveat | Notebook §5.2 decisive-range table and customer exploratory table |
| C1-K5-02 | **major** | Monte Carlo q presented as confirming the null, although it is resolution-limited (6 customer rules at the floor). | "Can confirm a null" removed; Monte Carlo non-rejection is now described as *consistent with* the verdict, with the floor count and smallest q (0.060 / 0.066) | §5.2 text; observations; report §6.2 |
| C1-K5-03 | **major** | Calibration was checked only in the resolvable range (0.02–0.5), and "tracks closely" was generalised from there. | Decisive-range check added from existing columns: transaction tail/MC about 1.0 (normal about 0.4, anti-conservative); customer tail/MC about 3 (normal about 0.9). Wording corrected in all documents, including the Medium article | §5.2 `dec` table |
| C1-K0-04 | **major** | The "pre-declared" criteria box hid that the switch to the tail p-value was post hoc. | Criteria box now states the original statistic (Monte Carlo p, B = 499) and lists both amendments | Notebook introduction |
| C1-K5-05 | minor | The report contradicted itself on whether the amendments made the test easier. | §1 now matches §6.2: the first amendment could only make significance easier, the second made it harder | Report §1 |
| C1-K5-06 | minor | Conclusions overclaimed ("no associations that can be distinguished", "patterns that chance explains"). | Restated as "no association was **established** at the pre-declared standard; non-rejection is not proof of absence; several borderline" | Findings 5, conclusion, report §8, article |
| C1-K5-07 | minor | "Popularity baseline that these rules do not beat" was never tested; the yogurt → whole milk q quoted only the conservative tail. | "Not evaluated against" wording; both q values quoted (Monte Carlo 0.15, tail 0.48) | Recommendation 3, report §6.5 |
| C1-K5-08 | minor | ρ 0.17 (2014-only rules) was set beside the two best candidates, which do replicate. | Statements separated; candidates' per-year lifts given (1.66 / 1.32; 1.35 / 1.42) | Observations, report §6.3 |
| C1-K5-09 | minor | Coin-flip baseline ignores the size effect; customer ρ 0.60 rests on 5 rules; 2014-only mining floor is about 8 trips (< 15). | All three stated explicitly in §5.3 text, observations and report | — |
| C1-K4-10 | minor | "Under 3 s" contradicted by 5.02 s; rounding made sensitivity rows look duplicated and "smallest possible p" print as 0.000; run times inconsistent. | "At most about 5 s"; tables rounded to 4 decimals; one measured run time (1,180 s) in README and notebook | §4.2, §5.2, README |
| C1-K5-11 | minor | "Cannot reach" with B = 499 overstated (about 10 tied rules would reach q < 0.05). | "Practically unreachable (would need about ten rules tied at the floor)" | §5.2 problem 3, article |
| C1-K5-12 | nice-to-have | BH over rules vs unique itemsets. | Itemset-level BH added from existing p-values: smallest tail q 0.061 / 0.40, Monte Carlo 0.073 / 0.091 (same conclusions) | §5.2 `dec` table |
| C1-K5-13 | nice-to-have | Curveball mixing not diagnosed; pooled comparison uses B = 499. | Stated as limitations | §5 limitations, report §9 |
| C1-K5-14 | nice-to-have (new experiment) | Larger-B or year-stratified customer null would resolve C1-K5-01. | **Not run** (the scope was frozen by the project owner); listed as a limitation and as the way to resolve the inconclusive level | Report §9 |

**Effect on results.** No number changed. The interpretation changed: the trip-level negative result is well supported, the
customer-level result is inconclusive, and its 15 borderline rules are reported as exploratory. Notebook re-executed (see
`reports/verification_log.md`).

## Review cycle 2

A new reviewer instance (fresh context, same persona, read-only) did a focused check of the cycle-1 corrections. The scope was
frozen by the project owner, so no new experiments were run.

**Verdict: MINOR REVISION.** The reviewer verified every cycle-1 number against `models/*.csv`:
- customer level: 15 rules with normal q ≤ 0.05, covering 7 itemsets, 13 of them stable;
- transaction level: 32 rules with normal q ≤ 0.05;
- both levels: no rule with tail q or Monte Carlo q ≤ 0.05; smallest Monte Carlo q 0.060 / 0.066; 6 customer rules at the floor.

C1-K5-01/02/03/05/07/08/09/10/11/12/13/14 were RESOLVED. C1-K0-04 and C1-K5-06 were PARTIAL.

| ID | Finding | Change implemented |
|---|---|---|
| C2-01 | Several documents still called the amended tail p "pre-specified"; the article said "I kept the test I had declared". | Reworded everywhere to "the amended decision statistic (conservative tail p)". The article now says it kept the tail test it had switched to rather than changing the test a second time. |
| C2-02 | Residual overclaim: "largely explained by basket size, popularity and the year effect" and "leaves nothing on the knowledge side" conflict with an inconclusive customer level. | Now: at trip level the patterns do not survive the null; at customer level the evidence is inconclusive. The takeaway now reads "nothing established, only candidates to test". |
| C2-03 | The article omitted the year-effect caveat for the 15 customer rules. | Caveat added (customer baskets span both years; sausage ×4.6 in 2015). |

No numerical result changed in either cycle.

## Final status

**Accepted with documented limitations** after two review cycles:
- trip level: a well-supported negative result (no validated rule);
- customer level: inconclusive, with 15 exploratory borderline rules that may reflect the 2014/2015 year effect.

Open limitation (not run because the scope was frozen): a larger-B or year-stratified customer-level null model would resolve
the customer level. Verification is in `reports/verification_log.md`.

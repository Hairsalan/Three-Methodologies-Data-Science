# I Mined 1,030 Association Rules From a Grocery Dataset. None of Them Survived.

*A KDD walkthrough of the Kaggle Groceries data, and why "lift > 1" is not a discovery.*

> Draft for Medium. **Not published.** All numbers come from the project notebook (`03_KDD_Groceries.ipynb`).

Market basket analysis is often the first data-mining technique people learn: run Apriori, sort by lift, and announce that
people who buy sausage also buy yogurt. I ran it on the popular Kaggle *Groceries* dataset, following the KDD process
(Selection → Preprocessing → Transformation → Data Mining → Interpretation/Evaluation). I took the last step seriously and
ended up with an unusual result: **zero validated rules**. This article explains how I got there and why that is the
correct answer.

## Decide what "knowledge" means before you mine

Fayyad and colleagues define KDD as finding patterns that are *valid, novel, useful and understandable*. To make "valid"
testable, I wrote down four criteria before mining anything:

1. the itemset appears in at least 15 baskets;
2. lift > 1;
3. it beats a null model that keeps every basket's size and every item's popularity, with false-discovery-rate control;
4. lift > 1 in both 2014 and 2015.

Writing them first matters, because after you have seen a rule with a lift of 2.18 it is very tempting to explain it away.

## Selection and preprocessing: the boring part that isn't

The data has 38,765 lines of (member, date, item) and no receipt ID, so a "trip" is a member's items on one date. The
"customer" level, a member's items over two years, is a second lens.

Preprocessing found 759 exact duplicate lines. These are probably a quantity of 2 or a double entry; either way, the basket is
the same, so they were removed. Labels needed lower-casing and stripping (440 lines had stray spaces), but no two spellings
of one product turned up.

## Transformation: the plot twist

Each trip has 2.5 items on average, and half of all purchases are just 19 of the 167 products. Then came the surprise. When
I split the data by quarter, **mean basket size was about 2.26 in every quarter of 2014 and about 2.86 in every quarter of
2015.** It is a step at New Year, not a trend. Some products jumped with it: frankfurters ×7.5, sausage ×4.6, pork ×3.4.

I can't tell from the data whether this was a change in the store or in how the data was recorded. But I can tell what it
does to association mining: **two products that both became more common in 2015 look "associated" when the years are pooled**,
even if they are independent within each year.

## Data mining: the easy part

Apriori at support 0.001 (at least 15 trips) produced 240 trip-level rules with lift > 1. The median lift is 1.12 and the best
confidence is 0.26. The top rule by lift is {sausage} → {whole milk, yogurt}, with lift 2.18, based on 22 trips. At customer level
(support 2%, confidence 0.3) there are 790 rules.

One more surprise: among the 15 most popular products, 94% of pairs have lift **below** 1. With two items per trip, popular
products compete for very few basket slots. Basket size shapes co-occurrence, and that is the key to what follows.

## Evaluation: three ways to be fooled

**1. The textbook test.** Fisher's exact test, with FDR control, declares **618 of the 790 customer-level rules significant**.
But a customer with 26 items co-buys almost everything. I used the *curveball* algorithm (Strona et al., 2014), which shuffles
the purchase matrix while keeping every basket's size and every product's total exactly. Under that null model, the expected
co-occurrence is higher than under independence (median 107 vs 93 baskets). Against it, **none** of the 790 rules passes my
pre-declared test. A handful come close, as I explain below.

**2. Too few randomisations.** My first run used 499 shuffles. The smallest possible p-value is then 1/500 = 0.002, and with
240 rules the false-discovery correction needs something closer to 0.0002. "Nothing is significant" was practically guaranteed,
whatever the data. I raised the number of shuffles to 1,999 and added a tail p-value estimated from the null distribution's mean
and SD, taking the more conservative of a normal and a Poisson tail. A reviewer then checked it where it matters, for the
smallest p-values. At trip level it matches the Monte Carlo p-values. At customer level it is about 3× too conservative, and
the plain normal tail would have passed 15 rules (mostly involving yogurt and sausage). I kept the conservative tail test I had switched to, rather than changing the test a second time, but I report that level as
**inconclusive**, not "nothing there". Customer baskets span both years and cannot be shuffled within a year, and sausage
rose 4.6× in 2015, so these may be year effects. I treat them as exploratory.

**3. The year effect.** With the shuffles pooled across years, 22 trip-level rules passed. When I shuffled *within* each year,
none did. The famous sausage–milk–yogurt triple occurs only in 2015, and its year-adjusted lift is 1.37–1.76 instead of up to 2.18.
The closest survivors, {napkins} ↔ {pastry} and {brown bread} ↔ {canned beer}, stop at q = 0.066.

And stability? Rules mined on 2014 alone barely carry over into 2015: their lifts correlate at ρ = 0.17, and the median lift
falls from 1.20 to 0.93. That is regression to the mean, as noise would produce.

## What the retailer gets from "nothing"

* **Don't act on these rules.** No shelf moves or bundles should be based on patterns that have not been distinguished from chance.
* **Treat the two closest candidates as hypotheses** and test them with a cheap in-store experiment that has a control period.
* **Customer-level rules mostly restate popularity.** "53% of yogurt buyers buy whole milk" sounds impressive until you see that
  46% of *all* customers buy whole milk.
* **Explain the 2015 break** before any further analysis, and **collect receipts, quantities and categories**. With those, basket
  analysis can become informative.

## What I take away

1. **Lift > 1 is a description, not a discovery.** Ask "compared with what?" A null model that keeps basket sizes is the right
   comparison for basket data.
2. **Check the time structure before pooling.** A step change in the data can manufacture associations.
3. **Test your test.** A permutation test with too few permutations, followed by an FDR correction, can practically never succeed.
   And check an approximate p-value where decisions are made, not only where it is convenient.
4. **A negative result is a KDD result.** The process exists to separate knowledge from patterns. Sometimes the separation
   leaves nothing established on the knowledge side, only candidates to test, and that is worth knowing before money is spent.

*Code, notebook, tests and the rule explorer app (run locally; not publicly deployed) are in the project repository.*

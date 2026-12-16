# Accurate, Not Fair: Walking a Census Income Model Through SEMMA

*Draft article. It has not been published. All numbers come from the project notebook
(`02_SEMMA_Adult_Income.ipynb`), executed end to end.*

---

Can you predict whether someone earns more than $50K a year from a handful of census answers? With the classic **Adult**
dataset (32,561 people from the 1994 US Census) the answer is a clear yes. The more interesting question, and the one
this project spent most of its effort on, is: **for whom does the model work, and what does "removing sex and race" achieve?**

I used **SEMMA**, SAS's five-step data-mining sequence: **Sample, Explore, Modify, Model, Assess**. Here is how each
step shaped the result.

## 1. Sample: earn the right to trust your test set

Before anything else I removed **24 exact duplicates**. They are identical in all 15 columns, including a census sampling
weight, which makes coincidence implausible. Duplicates that end up in both training and test data inflate your scores.

Then: how to split? I simulated 500 samples of 1,000 people under two designs. Simple random sampling estimates the high-income
rate with a standard deviation of 1.3 points. **Stratifying on income × sex makes that zero**, by construction. On
variables I did *not* stratify on, the gain is much smaller (SD ratio 0.98 for mean age), which is a useful reality check on
what stratification can do.

The final design is a 60/20/20 train / validation / test split, stratified on income × sex. The partitions are balanced:
every standardized mean difference is at most 0.014, far below the usual 0.1 threshold. (Chi-square and KS tests did not reject
either, but for a random split that is expected rather than informative.)

## 2. Explore: only the training data, and it talks back

Exploration ran on the training partition only. A few findings drove everything afterwards:

* **Missing values are not random.** Every person with a missing workclass also has a missing occupation, and they
  earn >50K far less often (10% vs 25%). So "missing" became its own category instead of being imputed away.
* **Capital gain is wild:** 92% zeros, skewness 12, and a top-code at $99,999. All 95 top-coded people earn >50K.
* **`education` and `education_num` are the same variable** (an exact 1:1 mapping).
* **`relationship` is a sex variable in disguise:** "Husband" is 7,898 men and 0 women. Remember this one.

## 3. Modify: every change cites a finding

| Finding | Change |
|---|---|
| informative missingness | `Unknown` category |
| 41 countries, 90% US | US / Non-US / Unknown |
| 7 marital statuses, 3 income regimes | Married / Previously / Never married |
| extreme skew | log(1 + capital gain / loss) |
| redundancy, sampling weight | drop `education`, `fnlwgt` |

I also built **two feature sets**: *full*, and *unaware* (no sex, no race), so the Assess phase could measure what
"fairness through unawareness" actually does.

## 4. Model: rules first, results second

Before looking at any result I fixed three rules:
1. pick algorithm and settings by validation PR-AUC;
2. deploy the unaware version unless it loses more than 0.01 PR-AUC;
3. set the threshold that maximises validation F1.

After 132 configurations, **gradient boosting** won (validation PR-AUC 0.830, vs 0.777 for a decision tree and 0.742
for logistic regression). Dropping sex and race cost **0.001**, so the unaware model was chosen, with threshold 0.36.

One lesson from the review of this project: scikit-learn's gradient boosting switches on **early stopping automatically**
once there are more than 10,000 training rows. My first "400-iteration" model had quietly stopped at 222. Set it explicitly.

## 5. Assess: two different questions

**Is it accurate?** On the 6,508 test records:

| | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Majority baseline | 0.500 | 0.241 | 0.000 |
| Logistic regression | 0.900 | 0.736 | 0.689 |
| Decision tree | 0.909 | 0.784 | 0.697 |
| **Gradient boosting** | **0.928** | **0.829** | **0.729** |

The bootstrap intervals for the PR-AUC gain over logistic regression ([+0.077, +0.107]) and over the tree ([+0.036, +0.053])
exclude zero. Logistic regression stops improving at about 4,000 training rows. Boosting is still creeping up at 19,500 rows,
so more data would help it a little.

**Is it fair?** Here the picture changes.

* The model flags **34% of men and 12% of women** as high earners, close to the 1994 base rates (31% vs 11%). It faithfully
  reproduces the pay gap in its training labels.
* It also **misses high-earning women more often**: true positive rate 0.78 for men vs 0.72 for women, a gap of 0.068
  (bootstrap CI [0.012, 0.127]).
* **Removing sex did almost nothing, and removing proxies is a trade-off.** The remaining features predict sex with ROC-AUC 0.935
  (still 0.860 without `relationship`, so the information is spread over many features). I re-trained without `relationship`: the
  TPR gap **widened** to 0.138 (paired bootstrap CI of the change [+0.03, +0.12]) as women's recall fell from 0.72 to 0.64. Also
  dropping marital status clearly narrowed the selection and false-positive gaps, but cost 0.07 PR-AUC, and its effect on the TPR gap
  could not be determined. I did not decompose where the remaining disparity comes from, so I make no claim about its cause.
* **Can we fix it?** Separate thresholds for men (0.37) and women (0.25) closed the TPR gap (to −0.01) at a cost of 0.009 F1.
  But the selection-rate gap stayed large (0.174), and the precision gap *widened* (0.055 → 0.167). Because selection rate =
  TPR × base rate + FPR × (1 − base rate), equal selection rates *and* equal error rates are impossible for a useful model when base
  rates differ. Choosing which to equalise is a policy decision, not a modelling one.

Small groups need honesty too. Two race groups have **7 and 8 positives** in the test set. Their true positive rate intervals
span from about 0.5 to 1, so no conclusion about them is possible.

## What I take away

1. **Accuracy and fairness are separate assessments.** A 0.93 AUC says nothing about who bears the errors.
2. **Dropping protected attributes, or their proxies, is not a fairness method.** Here it changed little, widened the TPR gap, or
   bought selection and false-positive parity with accuracy, just as per-sex thresholds trade one gap for another.
3. **Test your explanations.** "Unawareness fails because of proxies" sounded right; the ablation showed a more mixed picture.
4. **SEMMA's structure helped.** Representative partitions, exploration on training data only, finding-driven
   modifications and a separate Assess phase made every number traceable. But SEMMA has no business or ethics phase, so
   those questions had to be built into Assess deliberately.

The project includes a small Streamlit scorer. It shows a permanent warning: *teaching and aggregate analysis only, not for
decisions about individuals*. A model trained on 1994 incomes in nominal dollars has no business deciding anything about
anyone today.

*Code, notebook and full methodology report are in the project repository (folder `02_SEMMA_Adult_Income`).*

**References:** Becker & Kohavi (1996), UCI Adult dataset; Hardt, Price & Srebro (2016), *Equality of Opportunity in
Supervised Learning*; Kleinberg, Mullainathan & Raghavan (2016), *Inherent Trade-Offs in the Fair Determination of Risk
Scores*; Ding et al. (2021), *Retiring Adult*.

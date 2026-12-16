# Who's About to Cancel? Predicting Telecom Churn the CRISP-DM Way

*A walk through all six CRISP-DM phases on a public (fictional) IBM sample dataset, with the code, the numbers and the mistakes.*

> Draft for Medium. Not yet published.

---

Every subscription business has a slow leak. In telecom it is called **churn**: customers quietly
leaving each month. If you could spot them before they go, a retention team could step in with
an offer. But which customers, which offer, and is it worth the money?

I tried to answer this with the **IBM Telco Customer Churn** dataset (7,043 customers, 21 columns) and
**CRISP-DM** (2000), one of the most widely used process models for data mining projects. (It is not the oldest: the KDD process of Fayyad et al. dates from 1996.) My aim was
to *actually follow* the methodology instead of naming its phases and jumping straight to XGBoost.
Here is what that looked like.

## The research question
> *Can we identify customers likely to leave a telecommunications provider and generate actionable retention recommendations?*

There are two halves: **prediction** (who) and **recommendation** (what to do). CRISP-DM is good
at keeping the second half in view.

## Phase 1: Business Understanding (before touching the data)
CRISP-DM's first phase is the one people skip most often. I wrote down:

* **The business objective:** rank customers so that a limited retention budget reaches as many future churners as possible.
* **Success criteria, set in advance:** ROC-AUC ≥ 0.80, recall ≥ 0.70 at the operating point, and a campaign that earns more than "call everyone" or "call randomly".
* **The economics.** The dataset has none, so I *assumed* them openly: a contact costs $50, 30% of contacted churners are saved, and a saved customer is worth $500.

These numbers give a neat result: calling someone pays off when their churn probability is above
**50 / (0.3 × 500) = 1/3**. Keep that number in mind.

## Phase 2: Data Understanding
Some facts worth knowing:

* **26.5% churn.** A model that always predicts "stays" is 73.5% accurate and completely useless. Accuracy is out; precision, recall and PR-AUC are in.
* **11 "missing" TotalCharges values.** All 11 belong to customers with *zero* tenure. They have not been billed yet, so the true value is 0. This is a good example of checking *why* data is missing before imputing.
* **Contract type is the strongest single signal** (Cramér's V 0.41). Month-to-month customers churn at 43%; two-year customers at 3%.
* **No association was detected for gender** (Cramér's V 0.009, p = 0.47). That is not proof of zero effect, but any effect is negligible.

![Churn rate by category](../figures/p2_churn_rate_by_category.png)

The most useful picture was a contract × tenure heatmap. **Month-to-month customers in their
first six months churn at 55%.** Two-year customers in their first two years: 0%.

![Contract × tenure](../figures/p2_contract_tenure_heatmap.png)

## Phase 3: Data Preparation
Minimal and leak-proof:
* Fix `TotalCharges` (blank → 0 for new customers), drop `customerID`, encode the target.
* Two engineered features: the number of subscribed services and the average monthly spend.
* Split 80/20, stratified, **before** fitting anything. Scaling and one-hot encoding live inside a scikit-learn `Pipeline`, so they only ever see training folds.

A small honesty moment: I first justified `num_services` with "fewer services, more churn". When I
checked the data, the relationship turned out to be an inverted U (11% churn with 1 service, 45% with 3, 5% with 9).
I fixed the claim. CRISP-DM's arrows between phases are there for exactly this.

## Phase 4: Modeling
Four candidates, same 5-fold cross-validation, PR-AUC as the yardstick:

| Model | CV PR-AUC | CV ROC-AUC |
|---|---|---|
| Always-predict-prior | 0.265 | 0.500 |
| Logistic regression | 0.660 ± 0.019 | 0.845 |
| Random forest | 0.663 ± 0.018 | 0.847 |
| Gradient boosting | 0.664 ± 0.027 | 0.849 |

Before seeing these numbers I had written down a rule: *if a complex model is within one standard
deviation of logistic regression, take logistic regression.* The gap was 0.005 against an SD of 0.019,
so the simple model won. A paired test on the same folds agreed: no significant difference
(corrected t-test p = 0.37 and 0.52). With only five folds the test has little power, so this means
"no evidence of a difference", not "identical".

Here is the core of the setup: preprocessing lives *inside* the pipeline, so cross-validation can never leak:

```python
pipe = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
gs = GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
                  scoring="average_precision", cv=StratifiedKFold(5, shuffle=True, random_state=42))
gs.fit(X_train, y_train)
```

Then the threshold. Instead of the default 0.5, I picked the threshold that maximised expected campaign
profit on out-of-fold training predictions. It came out at **0.33**, the same as the
break-even 1/3 from Phase 1. That is consistent with the probabilities being well calibrated *near
0.33*: Phase 5 measured 0.341 predicted vs 0.326 observed in that decile, with an overall Brier score of 0.138.

## Phase 5: Evaluation (against the business goal)
The locked test set (1,409 customers) was never used for any modeling decision. Evaluated on it:

* **ROC-AUC 0.841** (95% CI 0.818–0.862), **PR-AUC 0.634** (a random ranker would get 0.265)
* At threshold 0.33: **recall 0.717** (CI 0.669–0.760), **precision 0.537**. We reach about 72% of churners, and about every second call is to a real churner. The 0.70 recall target is met, but only on the point estimate.
* **The top 10% riskiest customers churn at 75%**, a lift of 2.8×.

And in money, on the test set:

| Policy | Expected profit |
|---|---|
| **Model-targeted (499 customers)** | **+$15,250** (95% CI $11.6k–$18.6k) |
| Contact everyone | −$14,350 |
| Random 499 customers | ≈ −$5,200 |

I then varied the cost ($25–$100) and the success rate (15–50%). The model policy never lost to the alternatives.
When offers cost $100 and work only 15% of the time, the break-even probability is 100 / (0.15 × 500) = 1.33. No customer can be worth calling, and the model correctly contacts **nobody**. That is useful too.

One interesting point: on the test set gradient boosting *was* slightly better at ranking (paired bootstrap
ΔPR-AUC +0.005 to +0.049). I did not switch models, because choosing a model on the test set
turns it into a validation set. More importantly, the *profit* differences between the three models had
confidence intervals that comfortably include zero, so in business terms they are interchangeable.

## What should the retention team actually do?
The evidence points to six actions. I graded each by how strong its evidence is:
1. **Move month-to-month customers to 12-month contracts** (strong: odds ratio 3.4 vs two-year; 97.6% of flagged customers are month-to-month).
2. **Onboard new customers properly** (strong: tenure is the biggest single driver; 55% churn in months 0–6 on month-to-month).
3. **Bundle OnlineSecurity and TechSupport trials** (medium: among fiber month-to-month customers, 61% churn without either vs 28% with both).
4. **Nudge electronic-check payers to autopay** (weak: the association holds within month-to-month, 54% vs 32–34%, but the model barely uses payment method once it knows the rest).
5. **Investigate fiber value for money** at product level (new fiber month-to-month customers churn at **70%**).
6. **Contact everyone scoring ≥ 0.33** and re-tune as real costs become known.

I made one mistake along the way. I first sliced the customers into mutually exclusive segments. That quietly
deflated the churn rate of later segments (one dropped from 49% to 29%). I now define each segment independently.

All of these are correlations. The right next step is a pilot with a randomised control group.

## Phase 6: Deployment
The model (a 2 kB scikit-learn pipeline) and its metadata go into a small **Streamlit app**: enter a
customer, get a probability, a risk band and suggested actions. Batch CSV scoring is included, plus a CLI for the CRM export.
The monitoring plan uses the Population Stability Index for input drift and tracks realised PR-AUC once outcomes arrive.

![Streamlit app](../figures/app_screenshot.png)

## Limitations
The data is a fictional IBM sample. It has no timestamps, so there is no out-of-time test. Churners' tenure and charges
may be measured at exit, a subtle leak I cannot rule out. The campaign economics are assumed.
Feature importance is not causation.

## Lessons learned
1. **Phase 1 paid for itself.** Writing the economics down produced the threshold, the metric and the final verdict.
2. **Declare your selection rule before you see results.** Otherwise "the best model" is whatever you wanted.
3. **The simple model was enough.** Three algorithms, no detectable difference in CV, and paired profit-difference CIs that include zero. Interpretability decided it.
4. **Check your own claims.** The `num_services` correction took one line of pandas.

*Code, notebook and app: see the project repository (link to be added on publication).*

### References
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
- Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996). From data mining to knowledge discovery in databases. *AI Magazine* 17(3).
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning* 52.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot on imbalanced datasets. *PLoS ONE* 10(3).
- IBM Telco Customer Churn dataset: github.com/IBM/telco-customer-churn-on-icp4d

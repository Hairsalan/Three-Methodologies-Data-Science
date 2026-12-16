# Critique Log: SEMMA Adult Income

**Process.** Each review was done by a separate reviewer agent started in a *fresh context*, with no access to the
author's conversation. It used the assignment's reviewer persona: a demanding methodological expert who rejects
generic explanations and unsupported claims. The reviewer worked read-only. It inspected the executed notebook
outputs, the source code and every report, and recomputed statistics from the raw data and saved model to verify the
claims. The persona exists only for the reviewing exercise. No reviewer credentials are claimed in the reports.

**Pre-review self-check (author).** Before cycle 1, every number in `observations.md` and the reports was compared with
the executed outputs. This found and corrected the following:
1. The tree-split interpretation first read the threshold `log_capital_gain > 3.31` as raw log-dollars (about $26). The tree
   sees *standardised* inputs, so the threshold was converted back: about $7,200, and education_num ≥ 13.
2. Two claims were only read from figures (tree structure, "3.5–4× lift"). The notebook now prints the tree's top splits
   (`export_text`) and a decile-lift table (GB 3.85×, tree 3.70×, LR 3.44×).
3. The race-level fairness summary was dominated by groups with 7–8 positives (equal-opportunity difference 0.36). A summary
   restricted to groups with ≥ 30 positives was added (0.084).
4. The Limitations block still said intersectional groups were "not examined" (the sex × race table exists), and that the
   scorer was "not robust to out-of-range inputs" (`validate_input` now rejects them). Both were reworded.
5. A test's hand-calculated average precision was wrong (second positive at rank 3, not 4). The test was fixed; the code was correct.
6. Lessons from Project 1's review were applied in advance: scoring input validation, malformed-upload tests, ECE caveat
   (the constant baseline also has a low ECE: this caveat was itself an artefact of the ECE bug, see C1-S5-02), and the
   "> 2 SD" wording.

---

## Review cycle 1

**Verdict: MAJOR REVISION.** The reviewer reproduced the core pipeline from the raw data and the saved model:
- dedup count 24 and partitions 19,522 / 6,507 / 6,508;
- all test metrics and confusion counts;
- the validation threshold, and confirmed that the test-optimal threshold differs, so no test information was used;
- the subgroup tables, proxy AUC 0.935 and the tree back-transformations.

It also confirmed that the fairness definitions are correct, there is no leakage, all phases have the required documentation
elements, and 31 tests pass. Four major and twelve minor findings remained.

| ID | Sev. | Reviewer finding (summary) | Change implemented | Evidence after revision |
|---|---|---|---|---|
| C1-S4-01 | **major** | `HistGradientBoostingClassifier` used `early_stopping='auto'`, which is on above 10k rows. The "400-iteration" model stopped at 222 trees and held back 10% of train. The grid-edge statement about `max_iter` was void. | `early_stopping=False` set explicitly; `n_iter_` printed; all "400 iterations" statements removed | §4 prints `early_stopping = False`, `n_iter_ = 200` (selected config: 200 trees) |
| C1-S5-01 | **major** | The learning curve was confounded by the same switch (small sizes ran 400 trees, large sizes stopped early) and used one subsample. The "sufficient sample" claim was not shown. | Fixed regime at every size, 3 subsamples per size, SD band | LR flat from about 4k rows; GB 0.816 → 0.828 from 7.8k to 19.5k (SD about 0.003). Claim restated as "adequate for comparison, not saturated" everywhere |
| C1-S5-02 | **major** | `expected_calibration_error` split sorted rows into equal-count bins, so tied scores were binned arbitrarily (constant baseline: 0.0128 instead of about 0). The "baseline ECE" argument was an artefact. | Equal-width binning by score value (Guo et al.); unit tests with tied scores; bootstrap noise range reported; baseline argument replaced | Baseline ECE 0.000; GB 0.005 (bootstrap 0.006–0.016, upward-biased). **The same bug in Project 1 was fixed too** (see its critique log) |
| C1-S5-03 | **major** | The causal claim "unawareness fails *because* proxies reconstruct sex" was untested. The reviewer's ablation contradicted it. | Proxy-removal ablation added (re-fit, own validation threshold, test evaluation); explanation rewritten in notebook, observations, report, README and article; "almost perfectly" removed | Without `relationship`: TPR gap 0.068 → 0.138. Without relationship + marital: selection gap 0.143, PR-AUC 0.762, TPR gap 0.116 |
| C1-S4-02 | minor | Five of six tree/boosting optima were on grid edges, and the refusal to widen was unjustified (widening on validation uses no test data). | Grids widened (LR C 0.001–100; tree depth to 30, leaf to 200; GB lr 0.02–0.1, trees 200–800, leaves 7–31), 132 configurations; edge check for both feature sets; top-5 table | LR and tree interior. GB on the lr × trees ridge, top configs within 0.0014 PR-AUC; interior lr 0.05 / 400 trees within 0.0003 (full set) / 0.0006 (deployed unaware set). Selected model is now lr 0.1, 200 trees, threshold 0.36 |
| C1-S5-04 | minor | TPR gap reported as the bootstrap median (0.075) in some places and the point estimate (0.078) in others. | Point estimate with bootstrap CI everywhere | Now 0.068 [0.012, 0.127] consistently |
| C1-S5-05 | minor | "No accuracy cost of unawareness" rested on PR-AUC only; threshold metrics untested. | Paired bootstrap CIs for F1, recall and accuracy (full vs unaware); wording "no detectable *ranking* loss" | ΔF1 [−0.012, +0.004]; Δrecall [+0.034, +0.055]; Δaccuracy [−0.015, −0.006] |
| C1-S5-06 | minor | No per-group uncertainty; the post-hoc "≥ 30 positives" filter drops the worst age band; no error bars; age bands not ordered. | Wilson 95% CIs for selection rate and TPR per group; error-bar figure; ordered age bands; ≥ 30-positive table relabelled as a post-hoc sensitivity view | 17–25 TPR 0.370 [0.215, 0.558]; 26–35 0.650 [0.597, 0.700] vs 36–45 0.834 |
| C1-S5-07 | minor | Bootstrap scope not stated. | Scope paragraph (test-sample noise only) + seed variability from the learning curve | §5.3 text; report §6.1 |
| C1-S5-08 | minor | Declared "validation and test ROC-AUC ≥ 0.85", but only test was checked; the +0.2 PR-AUC margin was hidden in code. | Validation criterion added to the decision table; margin stated | Decision table: validation 0.928 ✔, test 0.928 ✔, PR-AUC margin > 0.20 ✔ |
| C1-S1-01 | minor | "Representativeness verified" rested on non-rejection of tests. | SMDs presented as primary evidence; tests described as secondary and not proof of equivalence | Notebook §1 completion criteria, observations, report, article |
| C1-APP-01 | minor | `native_country` not validated ("Mars" accepted); non-integer age / education accepted; headerless 14-column file rejected with a misleading message; Husband + Never-married accepted. | Country validated against the 41 observed values + `Other`; integer check; 14/15-column headerless detection with a clear error otherwise; Husband/Wife must be married (true for all 14,761 such records) | 8 new tests (39 in total), all pass |
| C1-MR-01 | minor | False claim: "equal opportunity and demographic parity cannot both hold". | Corrected: equal selection rates *and* equal TPR and FPR are incompatible for an informative classifier when base rates differ (selection = TPR·b + FPR·(1−b)); calibration vs error-rate balance attributed to Kleinberg / Chouldechova | Notebook §5.6, §5.8, report §6.3, article |
| C1-ART-01 | minor | The article overreached ("mathematically incompatible", the learning curve, "mostly through relationship"). | Article rewritten from the corrected results; "test your explanations" added as a takeaway | `reports/medium_article.md` |
| C1-DOC-01 | minor | README advertised a two-cycle review while cycle 1 was pending. | This log is now completed; cycle 2 is below | — |
| C1-DOC-02 | minor | "Test used only for the final assessment" contradicted by analyses added after seeing test results. | Transparency note in §4, README and report: wider grids, ablation, CIs and sensitivity views were added after test inspection; selection still used validation only | — |

**Effect on headline results.** Selected model: GB (unaware), lr 0.1, 200 trees, threshold 0.36. Test ROC-AUC 0.928, PR-AUC 0.829, F1 0.729
(before: 0.927 / 0.826 / 0.723). The qualitative conclusions on accuracy are unchanged. The *explanation* of the sex disparity changed (see C1-S5-03).
Notebook re-executed with 0 errors; 39 tests pass; CLI, live server check and screenshot redone (`reports/verification_log.md`).

## Review cycle 2

A new reviewer instance (fresh context, same persona, read-only) received the cycle-1 table and the revised project.

**Verdict: MINOR REVISION.** It independently reproduced test PR-AUC 0.8291, ROC-AUC 0.9276, ECE 0.0052 and the Wilson intervals;
39/39 tests passed. It confirmed that the learning curve's last point is not inflated by selection on validation (validation 0.8284,
test 0.8291).

**Part A: cycle-1 findings.** Resolved: C1-S4-01, C1-S5-01, C1-S5-02, C1-S4-02, C1-S5-04, C1-S5-05, C1-S5-06, C1-S5-07, C1-S5-08,
C1-MR-01, C1-DOC-02. Partially resolved, fixed in this cycle:
- C1-S5-03 → see C2-01;
- C1-S1-01 (stale "representativeness tests" wording in the demo script and walkthrough);
- C1-APP-01 → see C2-06;
- C1-ART-01 ("mostly via `relationship`" was false: AUC 0.860 without it);
- C1-DOC-01 (this section).

**Part B: new findings and changes**

| ID | Sev. | Finding | Change implemented | Evidence |
|---|---|---|---|---|
| C2-01 | moderate | Ablation conclusions exceeded the evidence. "Removing proxies does not shrink the gaps" is contradicted for selection and FPR gaps. "Disparity reflects legitimate predictors" was an untested causal and normative claim. No uncertainty for the ablation. Hyperparameters fixed but not stated. | Paired bootstrap CIs of every gap change; "not re-tuned" stated in the output; causal attribution and "legitimate" removed; conclusion restated as "a trade-off, not a fix" in the notebook §5.8, observations, report, README, article, demo script and app caption | −relationship: ΔTPR gap [+0.026, +0.115]. −relationship −marital: Δselection [−0.097, −0.062], ΔFPR [−0.100, −0.063], ΔTPR [−0.023, +0.117] (undetermined) |
| C2-02 | minor | Validation-noise size stated inconsistently (±0.01 vs "a few thousandths"). | One statement separating absolute noise (±0.015), paired differences and seed variability (±0.003) | Notebook §4 limitations, report §5 |
| C2-03 | minor | "Wilson intervals show which group differences exceed noise" treats overlap as a test. | Reworded: overlap does not imply absence; claimed differences use difference CIs | Notebook §5.6 |
| C2-04 | minor | Mitigation summary hid that proxy removal improves selection and FPR parity. | Proxy removal presented as a second trade-off option next to per-sex thresholds | README, article takeaways, findings 4 |
| C2-05 | low | Grid-edge claim unevidenced; 0.0003 figure belonged to the full set. | Beyond-edge probe added to §4; log figure corrected | Probe: lr 0.1–0.3 / 100–150 trees, best 0.8284 = grid optimum |
| C2-06 | low | Husband/Wife + Married-spouse-absent accepted; capitalised header (`Age`) treated as headerless, giving a misleading error. | Rule restricted to Married-civ-spouse / Married-AF-spouse; header detection and column names case-insensitive; 2 new tests | 41 tests pass |
| C2-07 | low | Report cited CIs not in `subgroup_metrics.csv`; notebook's "app path" check bypassed validation; stale "confirms adequacy" wording. | Wilson CI columns exported; check now calls `prepare_for_scoring`; wording fixed | `models/subgroup_metrics.csv` header; notebook §save |

**Part C: limitations the reviewer accepted as documented.** These are:
- a single split, with bootstrap CIs covering test-sample noise only;
- analyses added after inspecting test results, which are disclosed;
- boosting's optimum lies on a flat ridge;
- the learning curve uses hyperparameters tuned at full size;
- the bootstrap ECE is biased upwards, which is footnoted;
- small race and intersectional cells are reported descriptively only;
- label bias from 1994 data, binary census sex, and no monitoring;
- the intended-use restriction, and the possible illegality of per-sex thresholds.

## Final status

**Accepted with documented limitations** after two review cycles. All cycle-2 findings were addressed. No headline model metric changed
in cycle 2; only interpretation, uncertainty reporting and input validation did. Final verification is in `reports/verification_log.md`.

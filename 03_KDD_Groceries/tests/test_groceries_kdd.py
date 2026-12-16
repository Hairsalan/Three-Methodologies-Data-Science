"""Tests for the KDD Groceries project (run from the project folder: python -m pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
import groceries_kdd as gk  # noqa: E402

DATA = PROJECT_DIR / "data" / gk.DATA_FILE
needs_data = pytest.mark.skipif(not DATA.exists(), reason="raw data not downloaded")
RULES = PROJECT_DIR / "models" / "rules_transaction.csv"
needs_rules = pytest.mark.skipif(not RULES.exists(), reason="run the notebook first")


def lines():
    """Hand-made transaction lines: 3 trips of member 1/2, one duplicate line, one bad date, odd casing."""
    return pd.DataFrame({
        "Member_number": [1, 1, 1, 1, 2, 2, 2, 3],
        "Date": ["01-01-2015", "01-01-2015", "01-01-2015", "02-01-2015", "01-01-2015", "01-01-2015", "31-02-2015", "05-05-2014"],
        "itemDescription": ["Whole Milk ", "bread", "bread", "milk", "whole milk", "butter", "jam", "bread"],
    })


# ---------- Preprocessing / Transformation ----------
def test_preprocess_cleans_labels_dates_and_duplicates():
    clean, rep = gk.preprocess(lines())
    assert rep == {"rows_in": 8, "rows_missing_or_invalid": 1, "duplicate_lines_removed": 1, "rows_out": 6}
    assert "whole milk" in set(clean.itemDescription) and "Whole Milk " not in set(clean.itemDescription)
    assert clean.Date.dt.year.isin([2014, 2015]).all()


def test_build_baskets_both_levels():
    clean, _ = gk.preprocess(lines())
    t = gk.build_baskets(clean, "transaction")
    assert len(t) == 4                                    # (1, 1 Jan), (1, 2 Jan), (2, 1 Jan), (3, 5 May)
    assert t.loc[(1, pd.Timestamp("2015-01-01"))] == ["bread", "whole milk"]
    c = gk.build_baskets(clean, "customer")
    assert c.loc[1] == ["bread", "milk", "whole milk"]
    with pytest.raises(ValueError):
        gk.build_baskets(clean, "store")


def test_one_hot_consistency_and_fixed_columns():
    b = pd.Series([["a", "b"], ["b"], ["c", "a", "b"]])
    m = gk.one_hot(b)
    assert list(m.columns) == ["a", "b", "c"] and (m.sum(axis=1).tolist() == [2, 1, 3])
    m2 = gk.one_hot(pd.Series([["a", "z"]]), columns=["a", "b", "c"])  # unknown item ignored, columns fixed
    assert list(m2.columns) == ["a", "b", "c"] and m2.iloc[0].tolist() == [True, False, False]


# ---------- Mining: metrics against hand calculation ----------
def toy_matrix():
    # 10 baskets: A in 5, B in 4, A&B in 3, C in 2 (never with A)
    rows = [["A", "B"]] * 3 + [["A"]] * 2 + [["B"]] + [["C"]] * 2 + [["D"]] * 2
    return gk.one_hot(pd.Series(rows))


def test_rule_metrics_hand_calculation():
    _, rules = gk.mine_rules(toy_matrix(), min_support=0.2, min_lift=0.0)
    r = rules[(rules.antecedents == frozenset({"A"})) & (rules.consequents == frozenset({"B"}))].iloc[0]
    assert r.support == pytest.approx(0.3) and r["count"] == 3
    assert r.confidence == pytest.approx(3 / 5)
    assert r.lift == pytest.approx((3 / 5) / 0.4)                       # 1.5
    assert r.leverage == pytest.approx(0.3 - 0.5 * 0.4)
    assert r.conviction == pytest.approx((1 - 0.4) / (1 - 0.6))
    assert r.rule == "{A} -> {B}"


def test_mine_rules_empty_result():
    its, rules = gk.mine_rules(toy_matrix(), min_support=0.9)
    assert rules.empty and "lift" in rules.columns


def test_rule_metrics_on_holdout():
    _, rules = gk.mine_rules(toy_matrix(), min_support=0.2)
    hold = gk.one_hot(pd.Series([["A", "B"], ["A"], ["B"], ["E"]]), columns=toy_matrix().columns)
    m = gk.rule_metrics_on(rules, hold)
    ab = (rules.antecedents == frozenset({"A"})) & (rules.consequents == frozenset({"B"}))
    assert m[ab].iloc[0].confidence == pytest.approx(0.5) and m[ab].iloc[0].lift == pytest.approx(1.0)


# ---------- Evaluation ----------
def test_bh_fdr_matches_hand_calculation():
    q = gk.bh_fdr([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(q, [0.04, 0.0533333, 0.0533333, 0.20])


def test_curveball_preserves_margins_and_changes_matrix():
    rng = np.random.default_rng(0)
    m = np.random.default_rng(1).random((200, 15)) < 0.25
    r = gk.curveball(m, rng)
    assert (r.sum(axis=0) == m.sum(axis=0)).all() and (r.sum(axis=1) == m.sum(axis=1)).all()
    assert (r != m).any()


def test_null_model_detects_planted_association_and_not_noise():
    rng = np.random.default_rng(3)
    n = 600
    a = rng.random(n) < 0.2
    b = np.where(a, rng.random(n) < 0.7, rng.random(n) < 0.05)       # planted A -> B
    noise = rng.random((n, 4)) < 0.2
    X = pd.DataFrame(np.column_stack([a, b, noise]), columns=["A", "B", "n1", "n2", "n3", "n4"])
    _, rules = gk.mine_rules(X, min_support=0.02, min_lift=0.0)
    res = gk.null_model_test(rules, X, n_null=99, seed=0)
    planted = ((rules.antecedents == frozenset({"A"})) & (rules.consequents == frozenset({"B"}))).to_numpy()
    assert res.p_null[planted].iloc[0] <= 0.02 and res.null_adjusted_lift[planted].iloc[0] > 2
    noise_pairs = rules.antecedents.map(lambda s: s <= {"n1", "n2", "n3", "n4"}) & rules.consequents.map(lambda s: s <= {"n1", "n2", "n3", "n4"})
    assert (res.q_null[noise_pairs.to_numpy()] > 0.05).all()
    # tail p-value: far smaller than the Monte Carlo floor 1/(B+1) for the planted rule, non-significant for noise
    assert res.p_null_tail[planted].iloc[0] < 1e-4 and res.q_null_tail[planted].iloc[0] < 0.05
    assert (res.q_null_tail[noise_pairs.to_numpy()] > 0.05).all()


def test_null_tail_pvalue_is_the_conservative_of_normal_and_poisson():
    from scipy.stats import norm, poisson
    X = pd.DataFrame(np.random.default_rng(1).random((300, 4)) < 0.3, columns=list("abcd"))
    _, rules = gk.mine_rules(X, min_support=0.02, min_lift=0.0)
    res = gk.null_model_test(rules, X, n_null=49, seed=1)
    pn = norm.sf((res.observed - 0.5 - res.null_mean) / res.null_sd)
    pp = poisson.sf(res.observed - 1, res.null_mean)
    assert np.allclose(res.p_null_tail, np.maximum(pn, pp))
    assert ((res.q_null_tail >= res.p_null_tail - 1e-12)).all()


def test_fisher_pvalues_direction():
    _, rules = gk.mine_rules(toy_matrix(), min_support=0.2, min_lift=0.0)
    p = gk.fisher_pvalues(rules, toy_matrix())
    assert ((p >= 0) & (p <= 1)).all()


def test_prune_redundant():
    rules = pd.DataFrame({"antecedents": [frozenset({"a"}), frozenset({"a", "b"}), frozenset({"a", "c"})],
                          "consequents": [frozenset({"z"})] * 3, "confidence": [0.5, 0.4, 0.6]})
    kept = gk.prune_redundant(rules)
    assert kept.antecedents.tolist() == [frozenset({"a"}), frozenset({"a", "c"})]


# ---------- Using the knowledge ----------
def test_recommend_and_filter():
    rows = [["milk", "bread"]] * 3 + [["milk"]] * 2 + [["bread"]] + [["jam", "bread"]] * 2 + [["tea"]] * 2
    _, rules = gk.mine_rules(gk.one_hot(pd.Series(rows)), min_support=0.2, min_lift=0.0)
    rec = gk.recommend(["Milk "], rules)                   # input is normalised like the data
    assert rec.item.tolist() == ["bread"] and rec.because_of.tolist() == ["milk"]
    both = gk.recommend(["milk", "bread"], rules)         # items already in the basket are never suggested
    assert both.item.tolist() == ["jam"]
    f = gk.filter_rules(rules, "BREAD", side="consequent")
    assert len(f) > 0 and f.consequents.map(lambda c: "bread" in c).all()
    assert gk.filter_rules(rules, min_lift=10).empty


def test_rules_csv_roundtrip(tmp_path):
    _, rules = gk.mine_rules(toy_matrix(), min_support=0.2, min_lift=0.0)
    gk.rules_to_frame(rules).to_csv(tmp_path / "r.csv", index=False)
    back = gk.rules_from_csv(tmp_path / "r.csv")
    assert back.antecedents.tolist() == rules.antecedents.tolist()


def test_get_data_uses_existing_file_without_network(tmp_path, monkeypatch):
    (tmp_path / gk.DATA_FILE).write_text("x")
    monkeypatch.setattr(gk.urllib.request, "urlretrieve",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    assert gk.get_data(tmp_path) == tmp_path / gk.DATA_FILE


def test_get_data_falls_back_to_mirror(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(gk.shutil, "which", lambda name: None)
    monkeypatch.setattr(gk.urllib.request, "urlretrieve", lambda url, target: calls.append(url))
    gk.get_data(tmp_path)
    assert calls == [gk.PUBLIC_URL]


def test_load_raw_rejects_wrong_columns(tmp_path):
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        gk.load_raw(tmp_path / "x.csv")


# ---------- real data and exported artifacts ----------
@needs_data
def test_real_data_profile():
    clean, rep = gk.preprocess(gk.load_raw(DATA))
    assert rep == {"rows_in": 38765, "rows_missing_or_invalid": 0, "duplicate_lines_removed": 759, "rows_out": 38006}
    assert len(gk.build_baskets(clean, "transaction")) == 14963 and len(gk.build_baskets(clean, "customer")) == 3898
    assert clean.itemDescription.nunique() == 167


@needs_rules
def test_exported_rules_are_consistent():
    r = gk.rules_from_csv(RULES)
    assert (r["count"] >= 15).all() and (r["lift"] > 1).all()
    assert ((r.q_null >= r.p_null - 1e-12)).all() and ((r.q_null_tail >= r.p_null_tail - 1e-12)).all()
    assert (r.c3_valid == (r.q_null_tail < 0.05)).all()
    assert (r.validated == (r.c3_valid & r.c4_stable)).all()


@needs_rules
def test_rule_explorer_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PROJECT_DIR / "app" / "rule_explorer.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("rules" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("customer").run()
    assert not at.exception


def test_stratified_null_and_lift_remove_a_pure_period_effect():
    # Two periods; within each, A and B are independent, but both are far more frequent in period 2.
    rng = np.random.default_rng(5)
    n = 800
    period = np.repeat([1, 2], n // 2)
    pa = np.where(period == 1, 0.05, 0.5)
    X = pd.DataFrame({"A": rng.random(n) < pa, "B": rng.random(n) < pa, "c": rng.random(n) < 0.3})
    _, rules = gk.mine_rules(X, min_support=0.02, min_lift=0.0)
    ab = ((rules.antecedents == frozenset({"A"})) & (rules.consequents == frozenset({"B"}))).to_numpy()
    assert rules.lift[ab].iloc[0] > 1.4                                  # pooled lift is inflated by the period effect
    assert abs(gk.stratified_lift(rules, X, period)[ab].iloc[0] - 1) < 0.15
    pooled = gk.null_model_test(rules, X, n_null=99, seed=0)
    strat = gk.null_model_test(rules, X, n_null=99, seed=0, strata=period)
    assert pooled.p_null_tail[ab].iloc[0] < 0.001                         # pooled null is fooled
    assert strat.p_null_tail[ab].iloc[0] > 0.05                           # stratified null is not
    one = gk.stratified_lift(rules, X, np.ones(n))
    assert np.allclose(one, rules.lift)

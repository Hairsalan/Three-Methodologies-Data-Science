"""Tests for data processing, metrics, saved artifacts and the deployment interfaces.

Run from the project folder:  python -m pytest -q
Artifact tests require the notebook to have been executed once (models/ populated)
and the raw CSV in data/ (they are skipped otherwise).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "app"))
import telco_churn as tc  # noqa: E402

DATA = PROJECT_DIR / "data" / tc.DATA_FILE
MODEL = PROJECT_DIR / "models" / "churn_model.joblib"
META = PROJECT_DIR / "models" / "model_metadata.json"


def make_rows():
    base = {"customerID": "X", "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
            "Dependents": "No", "tenure": 0, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "Yes", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 80.0, "TotalCharges": " ",
            "Churn": "Yes"}
    second = dict(base, customerID="Y", tenure=10, TotalCharges="800.0", SeniorCitizen=1,
                  InternetService="No", OnlineSecurity="No internet service",
                  TechSupport="No internet service", Churn="No")
    return pd.DataFrame([base, second])


def test_clean_fixes_types_and_target():
    out = tc.clean(make_rows())
    assert out["TotalCharges"].tolist() == [0.0, 800.0]          # blank -> 0 for tenure 0
    assert out["SeniorCitizen"].tolist() == ["No", "Yes"]
    assert out["Churn"].tolist() == [1, 0]
    assert len(out) == 2                                          # no rows dropped


def test_clean_does_not_mutate_input():
    raw = make_rows()
    tc.clean(raw)
    assert raw["TotalCharges"].iloc[0] == " "


def test_add_features():
    out = tc.prepare(make_rows())
    # row 0: PhoneService, OnlineSecurity, TechSupport = 3 'Yes' + internet = 4
    assert out["num_services"].tolist() == [4, 1]
    assert out["avg_monthly_spend"].tolist() == [80.0, 80.0]      # tenure 0 -> MonthlyCharges
    assert set(tc.FEATURES) <= set(out.columns)
    assert tc.TARGET not in tc.FEATURES and tc.ID_COL not in tc.FEATURES


def test_prepare_works_without_target_column():
    out = tc.prepare(make_rows().drop(columns="Churn"))
    assert out[tc.FEATURES].isna().sum().sum() == 0


def test_metrics_against_hand_calculation():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1, 0.3])
    m = tc.classification_metrics(y, p, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(4 / 6)   # 0.9 beats 3 negatives, 0.2 beats 1 -> 4 of 6 pairs


def test_expected_profit():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.0])
    # 2 contacted * $50 cost; 1 true churner * 0.3 * $500 saved
    assert tc.expected_profit(y, p, 0.5) == pytest.approx(150 - 100)


def test_risk_band_and_actions():
    assert tc.risk_band(0.2, 0.33, 0.656) == "Low"
    assert tc.risk_band(0.4, 0.33, 0.656) == "Medium"
    assert tc.risk_band(0.7, 0.33, 0.656) == "High"
    acts = tc.recommended_actions({"Contract": "Month-to-month", "tenure": 3,
                                   "InternetService": "Fiber optic", "TechSupport": "No",
                                   "OnlineSecurity": "Yes", "PaymentMethod": "Electronic check"})
    assert any("12-month" in a for a in acts) and any("TechSupport" in a for a in acts)


@pytest.mark.skipif(not DATA.exists(), reason="raw data not downloaded")
def test_real_data_preparation():
    raw = tc.load_raw(DATA)
    data = tc.prepare(raw)
    assert data.shape[0] == 7043
    assert data[tc.FEATURES].isna().sum().sum() == 0
    assert data[tc.TARGET].mean() == pytest.approx(0.2654, abs=1e-3)


@pytest.mark.skipif(not (MODEL.exists() and DATA.exists()), reason="model not trained yet")
def test_saved_model_loads_and_scores_raw_rows():
    model = joblib.load(MODEL)
    meta = json.loads(META.read_text())
    raw = tc.load_raw(DATA).head(50)
    p = model.predict_proba(tc.prepare(raw)[tc.FEATURES])[:, 1]
    assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))
    assert 0 < meta["threshold"] < 1 and meta["features"] == tc.FEATURES
    assert meta["test_metrics"]["roc_auc"] > 0.8


@pytest.mark.skipif(not (MODEL.exists() and DATA.exists()), reason="model not trained yet")
def test_batch_scorer():
    import batch_score
    raw = tc.load_raw(DATA).head(100)
    out = batch_score.score(raw)
    assert len(out) == 100 and set(out.risk_band) <= {"Low", "Medium", "High"}
    assert out.churn_probability.is_monotonic_decreasing


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PROJECT_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Churn probability" in labels
    # change inputs to a long-tenure two-year customer -> risk must fall
    p_before = float(at.metric[0].value.rstrip("%"))
    at.slider[0].set_value(70).run()
    at.selectbox[0].set_value("Two year").run()
    p_after = float(at.metric[0].value.rstrip("%"))
    assert p_after < p_before


# ---------------------------------------------------------------- added after review cycle 1
def test_clean_blank_total_charges_with_positive_tenure():
    rows = make_rows()
    rows.loc[1, "TotalCharges"] = " "            # tenure 10, monthly 80 -> 800
    assert tc.clean(rows)["TotalCharges"].tolist() == [0.0, 800.0]


def test_pr_auc_against_hand_calculation():
    # ranking: 0.9(+) 0.6(-) 0.3(-) 0.2(+) 0.1(-)
    # AP = sum over positives of precision at their rank / n_pos = (1/1 + 2/4) / 2 = 0.75
    m = tc.classification_metrics([1, 1, 0, 0, 0], [0.9, 0.2, 0.6, 0.1, 0.3])
    assert m["pr_auc"] == pytest.approx(0.75)


def test_missing_input_columns():
    assert tc.missing_input_columns(make_rows()) == []
    assert tc.missing_input_columns(make_rows().drop(columns=["TechSupport"])) == ["TechSupport"]


def test_cramers_v_extremes():
    x = pd.Series(["a", "b"] * 50)
    v_perfect, p = tc.cramers_v(x, x.map({"a": 1, "b": 0}))
    assert v_perfect == pytest.approx(1.0) and p < 1e-10
    v_none, _ = tc.cramers_v(pd.Series(["a", "a", "b", "b"] * 25), pd.Series([0, 1, 0, 1] * 25))
    assert v_none == pytest.approx(0.0)


def test_psi_numeric_and_categorical():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert tc.psi(ref, rng.normal(size=5000)) < 0.02            # same distribution
    assert tc.psi(ref, rng.normal(loc=1.0, size=5000)) > 0.25   # strong shift
    cat_ref = pd.Series(["A"] * 50 + ["B"] * 50)
    assert tc.psi(cat_ref, cat_ref) == pytest.approx(0.0)
    assert tc.psi(cat_ref, pd.Series(["A"] * 90 + ["B"] * 10)) > 0.25
    assert tc.psi(cat_ref, pd.Series(["A"] * 50 + ["C"] * 50)) > 0.25   # unseen level


def test_expected_calibration_error():
    y = np.array([0, 1] * 50)
    assert tc.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert tc.expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_expected_calibration_error_tied_scores_sorted_labels():
    """A constant predictor equal to the base rate is perfectly calibrated, whatever the row order."""
    y = np.array([0] * 73 + [1] * 27)
    assert tc.expected_calibration_error(y, np.full(100, 0.27)) == pytest.approx(0.0)


def test_get_data_uses_existing_file_without_network(tmp_path, monkeypatch):
    (tmp_path / tc.DATA_FILE).write_text("x")
    monkeypatch.setattr(tc.urllib.request, "urlretrieve",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    assert tc.get_data(tmp_path) == tmp_path / tc.DATA_FILE


def test_get_data_falls_back_to_public_url(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tc.shutil, "which", lambda name: None)         # no kaggle CLI
    monkeypatch.setattr(tc.urllib.request, "urlretrieve", lambda url, target: calls.append(url))
    tc.get_data(tmp_path)
    assert calls == [tc.PUBLIC_URL]


def test_preprocessor_statistics_come_only_from_fit_rows():
    """Mechanism check (not a test of the notebook's split): the project's preprocessor learns its
    scaling statistics only from the rows passed to fit(), so fitting on X_train cannot leak test data."""
    rows = tc.prepare(pd.concat([make_rows()] * 3, ignore_index=True))
    train, test = rows.iloc[:4].copy(), rows.iloc[4:].copy()
    test["MonthlyCharges"] = 1000.0                   # extreme values only in "test"
    pre = tc.build_preprocessor().fit(train[tc.FEATURES])
    scaler = pre.named_transformers_["num"]
    assert scaler.mean_[tc.NUMERIC_FEATURES.index("MonthlyCharges")] == pytest.approx(80.0)


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
def test_batch_scorer_rejects_missing_columns():
    import batch_score
    with pytest.raises(ValueError, match="missing required columns"):
        batch_score.score(make_rows().drop(columns=["Contract"]))


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
def test_batch_scorer_rejects_empty_file():
    import batch_score
    with pytest.raises(ValueError, match="no rows"):
        batch_score.score(make_rows().iloc[0:0])


# ---------------------------------------------------------------- added after review cycle 2 (C2-01, C2-03)
def _valid_raw(n=3):
    raw = make_rows().drop(columns=["customerID", "Churn"])
    return pd.concat([raw] * n, ignore_index=True).head(n)


def test_validate_input_accepts_valid_rows():
    assert tc.validate_input(_valid_raw()) == []


@pytest.mark.parametrize("col,value,fragment", [
    ("tenure", "ten", "tenure"),                     # text in numeric field
    ("tenure", -1, "tenure"),                        # out of range
    ("MonthlyCharges", np.nan, "MonthlyCharges"),    # missing numeric
    ("Contract", "Weekly", "Contract"),              # unseen level
    ("TechSupport", np.nan, "TechSupport"),          # missing categorical
    ("SeniorCitizen", 2, "SeniorCitizen"),           # invalid code
    ("TotalCharges", "abc", "TotalCharges"),         # non-numeric charges
])
def test_validate_input_rejects_bad_values(col, value, fragment):
    raw = _valid_raw().astype(object)
    raw.loc[0, col] = value
    problems = tc.validate_input(raw)
    assert problems and any(fragment in p for p in problems)


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
@pytest.mark.parametrize("payload,fragment", [
    (b"", "empty"),                                          # 0-byte file
    (bytes(range(256)) * 4, "UTF-8"),                        # binary file
    (b"a,b\n1,2\n", "missing required columns"),            # wrong columns
    (b"a,b\n1,2\n1,2,3,4\n", "parsed"),                      # ragged rows -> ParserError
])
def test_upload_errors_become_value_errors(payload, fragment):
    """Every malformed upload must raise ValueError (shown by the app with st.error), never crash."""
    import batch_score
    with pytest.raises(ValueError, match=fragment):
        batch_score.score(batch_score.read_upload(payload))


@pytest.mark.skipif(not (MODEL.exists() and DATA.exists()), reason="model not trained yet")
def test_upload_roundtrip_of_real_csv():
    import batch_score
    out = batch_score.score(batch_score.read_upload(DATA.read_bytes()))
    assert len(out) == 7043


def test_max_share_shift():
    ref = pd.Series(["A"] * 55 + ["B"] * 45)
    assert tc.max_share_shift(ref, ref) == pytest.approx(0.0)
    assert tc.max_share_shift(ref, pd.Series(["A"] * 77 + ["B"] * 23)) == pytest.approx(0.22)

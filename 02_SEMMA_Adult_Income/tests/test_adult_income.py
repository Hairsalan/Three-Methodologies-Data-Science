"""Tests for the SEMMA Adult income project (run from the project folder: python -m pytest -q)."""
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
import adult_income as ai  # noqa: E402

DATA = PROJECT_DIR / "data" / ai.UCI_FILE
needs_data = pytest.mark.skipif(not DATA.exists(), reason="raw data not downloaded")


def raw_rows():
    """Two hand-made raw records in the UCI schema (one with '?' markers)."""
    return pd.DataFrame([
        {"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education_num": 13,
         "marital_status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family",
         "race": "White", "sex": "Male", "capital_gain": 2174, "capital_loss": 0, "hours_per_week": 40,
         "native_country": "United-States", "income": "<=50K"},
        {"age": 52, "workclass": np.nan, "fnlwgt": 209642, "education": "HS-grad", "education_num": 9,
         "marital_status": "Married-civ-spouse", "occupation": np.nan, "relationship": "Husband",
         "race": "Black", "sex": "Male", "capital_gain": 0, "capital_loss": 0, "hours_per_week": 45,
         "native_country": np.nan, "income": ">50K."},
    ])


# ---------- Sample / Modify ----------
def test_encode_target_handles_both_label_spellings():
    y = ai.encode_target(raw_rows())[ai.TARGET]
    assert y.tolist() == [0, 1] and "income" not in ai.encode_target(raw_rows())


def test_modify_transformations():
    m = ai.modify(raw_rows())
    assert m.loc[1, "workclass"] == "Unknown" and m.loc[1, "occupation"] == "Unknown"
    assert m.loc[1, "native_region"] == "Unknown" and m.loc[0, "native_region"] == "US"
    assert m.loc[0, "marital_group"] == "Never-married" and m.loc[1, "marital_group"] == "Married"
    assert np.isclose(m.loc[0, "log_capital_gain"], np.log1p(2174)) and m.loc[1, "log_capital_gain"] == 0
    for dropped in ["fnlwgt", "education", "marital_status", "native_country", "capital_gain"]:
        assert dropped not in m
    assert set(ai.FEATURES) <= set(m.columns)


def test_modify_does_not_mutate_input_and_maps_rare_workclass():
    raw = raw_rows()
    raw.loc[0, "workclass"] = "Never-worked"
    before = raw.copy()
    assert ai.modify(raw).loc[0, "workclass"] == "No-pay"
    pd.testing.assert_frame_equal(raw, before)


def test_unaware_feature_set_excludes_sensitive_attributes():
    assert not set(ai.SENSITIVE) & set(ai.FEATURES_UNAWARE)
    assert set(ai.FEATURES_UNAWARE) | set(ai.SENSITIVE) == set(ai.FEATURES)


@needs_data
def test_load_raw_real_file():
    df = ai.load_raw(DATA)
    assert df.shape == (32561, 15)
    assert (df == "?").sum().sum() == 0                     # '?' converted to NaN
    assert df["workclass"].isna().sum() == 1836
    assert ai.encode_target(df)[ai.TARGET].mean() == pytest.approx(0.2408, abs=1e-4)
    assert df.duplicated().sum() == 24


def test_preprocessor_statistics_come_only_from_fit_rows():
    """Mechanism check: the scaler learns from the rows passed to fit(), not from later data."""
    m = ai.modify(pd.concat([raw_rows()] * 3, ignore_index=True))
    m.loc[3:, "age"] = 1000
    pre = ai.build_preprocessor(ai.FEATURES).fit(m.iloc[:2])
    scaler = pre.named_transformers_["num"]
    assert scaler.mean_[ai.NUMERIC_FEATURES.index("age")] == pytest.approx(45.5)


# ---------- Assess ----------
def test_classification_metrics_hand_calculation():
    y = [1, 1, 0, 0, 0]
    p = [0.9, 0.4, 0.6, 0.2, 0.1]
    m = ai.classification_metrics(y, p, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["accuracy"] == 0.6
    assert m["balanced_accuracy"] == pytest.approx(0.5 * (0.5 + 2 / 3))
    assert m["roc_auc"] == pytest.approx(5 / 6)          # 5 of 6 positive-negative pairs ordered correctly
    assert m["pr_auc"] == pytest.approx(0.5 * 1 + 0.5 * (2 / 3))   # AP: precision 1 at rank 1, 2/3 at rank 3


def test_group_metrics_and_fairness_summary_hand_calculation():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.9, 0.1, 0.1, 0.1])
    g = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    gm = ai.group_metrics(y, p, g, threshold=0.5)
    assert gm.loc["A", "selection_rate"] == 0.5 and gm.loc["B", "selection_rate"] == 0.25
    assert gm.loc["A", "tpr"] == 0.5 and gm.loc["B", "tpr"] == 1.0
    assert gm.loc["A", "fpr"] == 0.5 and gm.loc["B", "fpr"] == 0.0
    assert gm.loc["A", "n_pos"] == 2 and gm.loc["B", "n_pos"] == 1
    fs = ai.fairness_summary(gm)
    assert fs["demographic_parity_ratio"] == 0.5 and fs["demographic_parity_difference"] == 0.25
    assert fs["equal_opportunity_difference"] == 0.5 and fs["equalized_odds_difference"] == 0.5


def test_expected_calibration_error():
    y = np.array([0, 1] * 50)
    assert ai.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert ai.expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_expected_calibration_error_tied_scores_sorted_labels():
    """A constant predictor equal to the base rate is perfectly calibrated, whatever the row order."""
    y = np.array([0] * 76 + [1] * 24)
    assert ai.expected_calibration_error(y, np.full(100, 0.24)) == pytest.approx(0.0)
    # two score values, each calibrated: 0.1 for 50 rows with 5 positives, 0.5 for 50 rows with 25 positives
    y2 = np.array([1] * 5 + [0] * 45 + [1] * 25 + [0] * 25)
    p2 = np.array([0.1] * 50 + [0.5] * 50)
    assert ai.expected_calibration_error(y2, p2) == pytest.approx(0.0)


def test_wilson_ci():
    lo, hi = ai.wilson_ci(8, 8)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.6756, abs=1e-3)   # textbook value for 8/8
    lo, hi = ai.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert all(np.isnan(ai.wilson_ci(0, 0)))


def test_age_band_edges():
    assert ai.age_band(pd.Series([17, 25, 26, 65, 66, 90])).astype(str).tolist() == \
        ["17-25", "17-25", "26-35", "56-65", "66+", "66+"]


# ---------- data access ----------
def test_get_data_uses_existing_file_without_network(tmp_path, monkeypatch):
    (tmp_path / ai.UCI_FILE).write_text("x")
    monkeypatch.setattr(ai.urllib.request, "urlretrieve",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    assert ai.get_data(tmp_path) == tmp_path / ai.UCI_FILE


def test_get_data_falls_back_to_uci(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ai.shutil, "which", lambda name: None)
    monkeypatch.setattr(ai.urllib.request, "urlretrieve", lambda url, target: calls.append(url))
    ai.get_data(tmp_path)
    assert calls == [ai.UCI_URL]


# ---------- input validation / scoring ----------
def test_validate_input_accepts_valid_rows_without_sensitive_columns():
    raw = raw_rows().drop(columns=["sex", "race", "fnlwgt", "education", "income"])
    assert ai.validate_input(raw) == []
    assert ai.prepare_for_scoring(raw)["workclass"].tolist() == ["State-gov", "Unknown"]


def test_validate_input_accepts_question_marks_and_kaggle_names():
    raw = raw_rows()
    raw.loc[1, ["workclass", "occupation", "native_country"]] = "?"
    raw.columns = [c.replace("_", ".") for c in raw.columns]          # Kaggle style: education.num
    assert ai.validate_input(raw) == []


@pytest.mark.parametrize("col, value, fragment", [
    ("age", -5, "age"), ("age", "forty", "age"), ("age", np.nan, "age"),
    ("hours_per_week", 200, "hours_per_week"), ("capital_gain", -1, "capital_gain"),
    ("workclass", "Astronaut", "unknown level"), ("relationship", np.nan, "relationship: 1 missing"),
    ("marital_status", "Married", "unknown level"),
    ("native_country", "Mars", "unknown level"), ("age", 39.7, "non-integer"),
    ("education_num", 12.5, "non-integer"), ("relationship", "Husband", "Husband/Wife"),
])
def test_validate_input_rejects_bad_values(col, value, fragment):
    raw = raw_rows()
    raw[col] = raw[col].astype(object)
    raw.loc[0, col] = value
    problems = ai.validate_input(raw)
    assert any(fragment in p for p in problems), problems
    with pytest.raises(ValueError, match="Invalid input"):
        ai.prepare_for_scoring(raw)


def test_validate_input_missing_columns_and_empty():
    assert "missing required columns" in ai.validate_input(raw_rows().drop(columns="age"))[0]
    assert ai.validate_input(raw_rows().iloc[:0]) == ["The file contains no rows."]


@pytest.mark.parametrize("payload, fragment", [
    (b"", "empty"),
    (bytes(range(256)) * 4, "UTF-8"),
    (b"a,b\n1,2\n", "No header row"),
    (b"age,b\n1,2\n", "missing required columns"),
    (b"a,b\n1,2\n1,2,3,4\n", "parsed"),
])
def test_upload_errors_become_value_errors(payload, fragment):
    import batch_score
    with pytest.raises(ValueError, match=fragment):
        batch_score.score(batch_score.read_upload(payload))


MODEL = PROJECT_DIR / "models" / "income_model.joblib"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run the notebook first")


@needs_model
def test_saved_model_and_metadata_are_consistent():
    model = joblib.load(MODEL)
    meta = json.loads((PROJECT_DIR / "models" / "model_metadata.json").read_text())
    assert meta["feature_set"] in ("full", "unaware") and 0 < meta["threshold"] < 1
    if meta["feature_set"] == "unaware":
        assert not set(ai.SENSITIVE) & set(meta["features"])
    proba = model.predict_proba(ai.prepare_for_scoring(raw_rows())[meta["features"]])[:, 1]
    assert proba.shape == (2,) and ((proba >= 0) & (proba <= 1)).all()


@needs_model
def test_batch_scorer_reads_headerless_uci_layout():
    import batch_score
    lines = raw_rows().assign(workclass=lambda d: d.workclass.fillna("?"), occupation=lambda d: d.occupation.fillna("?"),
                              native_country=lambda d: d.native_country.fillna("?"))
    payload = lines.to_csv(index=False, header=False).encode()
    out = batch_score.score(batch_score.read_upload(payload))
    assert len(out) == 2 and set(out.columns) == {"row", "p_income_gt_50k", "predicted_gt_50k"}


@needs_model
def test_batch_scorer_reads_headerless_uci_layout_without_label():
    import batch_score
    rows = raw_rows().drop(columns="income").fillna("?")
    out = batch_score.score(batch_score.read_upload(rows.to_csv(index=False, header=False).encode()))
    assert len(out) == 2


@needs_model
def test_batch_scorer_ignores_sex_and_race():
    """The deployed model is 'unaware': changing sex/race must not change any score."""
    import batch_score
    a = batch_score.score(raw_rows())
    b = batch_score.score(raw_rows().assign(sex="Female", race="Other"))
    pd.testing.assert_frame_equal(a, b)


@needs_model
def test_streamlit_app_runs_and_scores():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PROJECT_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1 and "teaching" in at.warning[0].value
    p_default = float(at.metric[0].value.rstrip("%"))
    at.slider[1].set_value(16)                         # education: doctorate
    at.selectbox[2].set_value("Married-civ-spouse")
    at.selectbox[3].set_value("Husband")
    at.run()
    assert not at.exception
    assert float(at.metric[0].value.rstrip("%")) > p_default


@needs_model
def test_batch_scorer_accepts_capitalised_header():
    import batch_score
    raw = raw_rows().drop(columns="income").fillna("?")
    raw.columns = [c.replace("_", ".").title() for c in raw.columns]      # e.g. "Age", "Education.Num"
    out = batch_score.score(batch_score.read_upload(raw.to_csv(index=False).encode()))
    assert len(out) == 2


def test_validate_input_rejects_husband_spouse_absent():
    raw = raw_rows()
    raw.loc[1, "marital_status"] = "Married-spouse-absent"          # row 1 is a Husband
    assert any("Husband/Wife" in p for p in ai.validate_input(raw))

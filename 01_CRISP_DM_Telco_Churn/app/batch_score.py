"""Command-line batch scorer.

Usage (from the project folder):
    python app/batch_score.py data/Telco-Customer-Churn.csv scores.csv
"""
import json
import sys
from pathlib import Path

import io

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from telco_churn import FEATURES, ID_COL, TARGET, prepare, risk_band, validate_input  # noqa: E402


def read_upload(data: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes; every parsing failure becomes a ValueError with a clear message."""
    if not data:
        raise ValueError("The file is empty.")
    try:
        return pd.read_csv(io.BytesIO(data))
    except UnicodeDecodeError:
        raise ValueError("The file is not UTF-8 text (is it really a CSV?).")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        raise ValueError(f"The file could not be parsed as CSV: {err}")


def score(raw: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(PROJECT_DIR / "models" / "churn_model.joblib")
    meta = json.loads((PROJECT_DIR / "models" / "model_metadata.json").read_text())
    threshold, high = meta["threshold"], meta["high_cutoff"]
    problems = validate_input(raw)               # validated BEFORE any transformation
    if problems:
        raise ValueError("Invalid input. " + " | ".join(problems))
    data = prepare(raw.drop(columns=[TARGET], errors="ignore"))
    probs = model.predict_proba(data[FEATURES])[:, 1]
    out = pd.DataFrame({ID_COL: raw[ID_COL].values if ID_COL in raw else range(len(raw)),
                        "churn_probability": probs.round(4),
                        "risk_band": [risk_band(p, threshold, high) for p in probs],
                        "contact": probs >= threshold})
    return out.sort_values("churn_probability", ascending=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as fh:
        result = score(read_upload(fh.read()))
    result.to_csv(sys.argv[2], index=False)
    print(f"Scored {len(result)} customers -> {sys.argv[2]} "
          f"({int(result.contact.sum())} recommended for contact)")

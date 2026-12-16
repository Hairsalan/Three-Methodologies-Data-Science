"""Command-line batch scorer for the SEMMA income model.

Usage (from the project folder):
    python app/batch_score.py data/adult.data scores.csv          # UCI file (no header)
    python app/batch_score.py my_people.csv scores.csv            # CSV with Kaggle/UCI column names

Intended use: teaching and aggregate analysis only. Not for decisions about individuals.
"""
import io
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from adult_income import RAW_COLUMNS, TARGET, prepare_for_scoring  # noqa: E402


def read_upload(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes; every parsing failure becomes a ValueError with a clear message.

    A file without a recognisable header (the raw UCI layout) gets the UCI column names.
    """
    if not data:
        raise ValueError("The file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(data), skipinitialspace=True)
        if "age" not in [str(c).strip().lower() for c in df.columns]:
            # no header: raw UCI layout, with (15 columns) or without (14 columns) the income label
            names = {len(RAW_COLUMNS): RAW_COLUMNS, len(RAW_COLUMNS) - 1: RAW_COLUMNS[:-1]}.get(df.shape[1])
            if names is None:
                raise ValueError(f"No header row found and {df.shape[1]} columns: expected a header, or the UCI "
                                 f"layout with 14 (no label) or 15 columns.")
            df = pd.read_csv(io.BytesIO(data), header=None, names=names, skipinitialspace=True)
    except UnicodeDecodeError:
        raise ValueError("The file is not UTF-8 text (is it really a CSV?).")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        raise ValueError(f"The file could not be parsed as CSV: {err}")
    return df


def load_model():
    model = joblib.load(PROJECT_DIR / "models" / "income_model.joblib")
    meta = json.loads((PROJECT_DIR / "models" / "model_metadata.json").read_text())
    return model, meta


def score(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate, transform and score raw rows. Raises ValueError for invalid input."""
    model, meta = load_model()
    data = prepare_for_scoring(raw.drop(columns=["income", TARGET], errors="ignore"))
    proba = model.predict_proba(data[meta["features"]])[:, 1]
    return pd.DataFrame({"row": range(1, len(data) + 1),
                         "p_income_gt_50k": proba.round(4),
                         "predicted_gt_50k": (proba >= meta["threshold"]).astype(int)})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        out = score(read_upload(Path(sys.argv[1]).read_bytes()))
    except ValueError as err:
        sys.exit(f"Error: {err}")
    out.to_csv(sys.argv[2], index=False)
    print(f"Scored {len(out)} rows -> {sys.argv[2]} "
          f"({int(out.predicted_gt_50k.sum())} predicted >50K, mean probability {out.p_income_gt_50k.mean():.3f})")

# Data: Adult Census Income

Raw data is **not committed** (see root `.gitignore`). The notebook downloads it automatically.

| Item | Value |
|---|---|
| Kaggle | https://www.kaggle.com/datasets/uciml/adult-census-income (file `adult.csv`, with header, `?` for missing) |
| UCI (used by default) | https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data (no header) |
| Dataset DOI | https://doi.org/10.24432/C5XW20 (Becker & Kohavi, 1996) |
| Expected local file | `data/adult.data` (or `data/adult.csv`; `load_raw()` reads both) |
| Size / shape | 3,974,305 bytes, 32,561 rows × 15 columns (UCI training file) |
| MD5 | `5d7c39d7b8804f071cdd1f2a7c460872` (UCI `adult.data`, retrieved 2026-12-15) |
| Content | 1994 US Census extract (Barry Becker); target `income` `<=50K` / `>50K` |

The Kaggle `adult.csv` holds the same 32,561 records as UCI `adult.data`, with a header row and dotted column names
(`education.num`). The UCI `adult.test` file is **not** used: SEMMA's own train/validation/test partitions are drawn
from the 32,537 de-duplicated records.

## Three ways to obtain it

1. **Automatic (default):** `get_data()` in `src/adult_income.py` uses a local file if present, otherwise the
   Kaggle API (if a token is configured), otherwise the UCI download.
2. **Kaggle API:**
   ```bash
   pip install kaggle
   # put kaggle.json (Kaggle > Settings > API > Create New Token) in ~/.kaggle/ with chmod 600
   kaggle datasets download -d uciml/adult-census-income -p data --unzip
   ```
   In Colab, set `DATA_SOURCE = "kaggle"` in the notebook. It asks you to upload `kaggle.json`.
3. **Manual upload:** download `adult.csv` from Kaggle in a browser and save it in `data/` (or in Colab set
   `DATA_SOURCE = "upload"`).

**Never commit `kaggle.json` or any API token.**

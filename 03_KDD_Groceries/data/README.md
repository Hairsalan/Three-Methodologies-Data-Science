# Data: Groceries dataset (Kaggle)

Raw data is **not committed** (see root `.gitignore`). The notebook downloads it automatically.

| Item | Value |
|---|---|
| Kaggle | https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset (file `Groceries_dataset.csv`) |
| Public mirror used by default | https://raw.githubusercontent.com/mrnirmdhni/Groceries_dataset/main/Groceries_dataset.csv |
| Expected local file | `data/Groceries_dataset.csv` |
| Size / shape | 1,103,280 bytes (CRLF line endings), 38,765 rows × 3 columns |
| MD5 | `b0f5c26394ad0f9572606ff706097770` (mirror copy, retrieved 2026-12-15; printed again by the notebook at load time) |
| Columns | `Member_number` (customer ID), `Date` (dd-mm-yyyy, 2014-01-01 to 2015-12-30), `itemDescription` (167 product labels) |

The mirror was checked to contain the same 38,765 rows and columns as the Kaggle file before it was used. The Kaggle page
does not document the data's original source (retailer, country), so it is treated as an anonymous retail sample.

## Three ways to obtain it

1. **Automatic (default):** `get_data()` in `src/groceries_kdd.py` uses a local file if present, otherwise the Kaggle API
   (if a token is configured), otherwise the public mirror.
2. **Kaggle API:**
   ```bash
   pip install kaggle
   # put kaggle.json (Kaggle > Settings > API > Create New Token) in ~/.kaggle/ with chmod 600
   kaggle datasets download -d heeraldedhia/groceries-dataset -p data --unzip
   ```
   In Colab, set `DATA_SOURCE = "kaggle"` in the notebook. It asks you to upload `kaggle.json`.
3. **Manual upload:** download the CSV from Kaggle in a browser and save it as `data/Groceries_dataset.csv`
   (or in Colab set `DATA_SOURCE = "upload"`).

**Never commit `kaggle.json` or any API token.**

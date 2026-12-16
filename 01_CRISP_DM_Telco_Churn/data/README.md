# Data: IBM Telco Customer Churn

Raw data is **not committed** (see root `.gitignore`). The notebook downloads it automatically.

| Item | Value |
|---|---|
| Kaggle | https://www.kaggle.com/datasets/blastchar/telco-customer-churn (file `WA_Fn-UseC_-Telco-Customer-Churn.csv`) |
| Public copy used by default | https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv |
| Expected local file | `data/Telco-Customer-Churn.csv` |
| Size / shape | 970,457 bytes, 7,043 rows × 21 columns |
| MD5 (after converting CRLF to LF) | `3b0bfab28a8101b4e4fdd08025a5c235` (IBM GitHub copy, retrieved 2026-12-15) |
| Licence / origin | IBM sample dataset (fictional telco), distributed for teaching and demos |

## Three ways to obtain it

1. **Automatic (default):** `get_data()` in `src/telco_churn.py` downloads the public copy.
2. **Kaggle API:**
   ```bash
   pip install kaggle
   # put kaggle.json (Kaggle > Settings > API > Create New Token) in ~/.kaggle/ with chmod 600
   kaggle datasets download -d blastchar/telco-customer-churn -p data --unzip
   mv data/WA_Fn-UseC_-Telco-Customer-Churn.csv data/Telco-Customer-Churn.csv
   ```
   In Colab, set `DATA_SOURCE = "kaggle"` in the notebook. It asks you to upload `kaggle.json`.
3. **Manual upload:** download the CSV from Kaggle in a browser, save it as `data/Telco-Customer-Churn.csv`
   (or in Colab set `DATA_SOURCE = "upload"`).

**Never commit `kaggle.json` or any API token.**

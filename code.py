"""
Task 1 - Data Preprocessing
Dataset : Wine Recognition - UCI Machine Learning Repository
Run     : python code.py
Needs   : pandas, numpy, scikit-learn  (all preinstalled in Google Colab)

What it does
  1. Downloads the raw dataset (only if raw_data_set.csv is not already present)
  2. Preprocesses it (missing values, duplicates, outliers, dtypes, encoding,
     scaling, renaming)
  3. Saves cleaned_data_set.csv and cleaned_data_set.zip
  4. Writes README.md with the REAL before/after numbers
"""
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------- CONFIG ----------------
DATASET_NAME = "Wine Recognition Dataset"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/109/wine"
DESCRIPTION = ("Results of a chemical analysis of wines grown in the same region of Italy from three "
               "different cultivars (13 numeric measurements such as alcohol, malic acid, ash, "
               "magnesium, flavanoids, colour intensity, proline). Copy used here is the one distributed with scikit-learn.")
RAW_PATH = Path("raw_data_set.csv")
CLEAN_PATH = Path("cleaned_data_set.csv")
ZIP_PATH = Path("cleaned_data_set.zip")
SUMMARY_PATH = Path("preprocessing_summary.json")
README_PATH = Path("README.md")
READ_KWARGS = {}             # e.g. {"sep": ";", "decimal": ","}
SENTINEL_MISSING = []        # values that secretly mean "missing", e.g. [-200, "?"]
DROP_COL_MISSING_PCT = 50    # drop columns with more than this % missing
IQR_FACTOR = 1.5
ONEHOT_MAX_UNIQUE = 10
TARGET_COL = "Cultivar"       # kept unscaled; set None if there is no target
# ----------------------------------------

summary = {}


def snake(name):
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    return re.sub(r"_+", "_", name).strip("_").lower()


# 0. Get the raw data
if not RAW_PATH.exists():
    # fallback: rebuild the raw file from the copy bundled with scikit-learn
    from sklearn.datasets import load_wine
    b = load_wine(as_frame=True)
    raw = b.data.copy()
    raw.insert(0, "Cultivar", b.target.map({0: "cultivar_1", 1: "cultivar_2", 2: "cultivar_3"}))
    raw.to_csv(RAW_PATH, index=False)

# 1. Load raw data and record the "before" state
df = pd.read_csv(RAW_PATH, **READ_KWARGS)
summary["rows_before"], summary["cols_before"] = df.shape
summary["missing_before_total"] = int(df.isna().sum().sum())
summary["missing_before_by_column"] = {
    c: int(n) for c, n in df.isna().sum().items() if n > 0}
summary["duplicates_before"] = int(df.duplicated().sum())
summary["categorical_columns_before"] = df.select_dtypes(
    include=["object", "string"]).columns.tolist()
print("Raw shape:", df.shape)

# 2. Rename columns
renamed = {c: snake(c) for c in df.columns if snake(c) != c}
df.columns = [snake(c) for c in df.columns]
summary["columns_renamed"] = renamed
if TARGET_COL:
    TARGET_COL = snake(TARGET_COL)
df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")

# 3. Sentinel values -> NaN, strip whitespace
if SENTINEL_MISSING:
    df = df.replace(SENTINEL_MISSING, np.nan)
for c in df.select_dtypes(include=["object", "string"]):
    df[c] = df[c].astype("string").str.strip().replace({"": pd.NA})

# 4. Correct data types
converted = []
for c in df.select_dtypes(include=["object", "string"]):
    as_num = pd.to_numeric(df[c], errors="coerce")
    if df[c].notna().any() and as_num.notna().sum() >= 0.9 * df[c].notna().sum():
        df[c] = as_num
        converted.append(f"{c} -> numeric")
        continue
    if any(k in c for k in ("date", "time")):
        parsed = pd.to_datetime(df[c], errors="coerce")
        if parsed.notna().sum() >= 0.9 * df[c].notna().sum():
            df[c] = parsed
            converted.append(f"{c} -> datetime")
summary["dtype_conversions"] = converted

# 5. Remove duplicates
n0 = len(df)
df = df.drop_duplicates().reset_index(drop=True)
summary["duplicates_removed"] = n0 - len(df)

# 6. Handle missing values
pct = df.isna().mean() * 100
drop_cols = [c for c in df.columns if pct[c] > DROP_COL_MISSING_PCT and c != TARGET_COL]
df = df.drop(columns=drop_cols)
summary["columns_dropped_high_missing"] = drop_cols
if TARGET_COL and TARGET_COL in df:
    df = df.dropna(subset=[TARGET_COL])
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
dt_cols = df.select_dtypes(include="datetime").columns.tolist()
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode().iloc[0])
for c in dt_cols:
    df[c] = df[c].ffill().bfill()
summary["missing_after"] = int(df.isna().sum().sum())

# 7. Outliers: IQR capping
outliers = {}
for c in num_cols:
    if c == TARGET_COL or df[c].nunique() <= 2:
        continue
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    if n_out:
        outliers[c] = n_out
        df[c] = df[c].clip(lo, hi)
summary["outliers_capped_per_column"] = outliers

# 8. Datetime -> numeric parts
for c in dt_cols:
    for part in ("year", "month", "day", "hour"):
        df[f"{c}_{part}"] = getattr(df[c].dt, part)
    df = df.drop(columns=c)

# 9. Encode categoricals
onehot, label = [], []
for c in cat_cols:
    if c == TARGET_COL or df[c].nunique() > ONEHOT_MAX_UNIQUE:
        if c == TARGET_COL:
            summary["target_label_mapping"] = {
                int(i): str(v) for i, v in enumerate(df[c].astype("category").cat.categories)}
        df[c] = df[c].astype("category").cat.codes
        label.append(c)
    else:
        onehot.append(c)
df = pd.get_dummies(df, columns=onehot, drop_first=True, dtype=int)
summary["one_hot_encoded"] = onehot
summary["label_encoded"] = label

# 10. Standardize numeric features (not binary dummies, not the target)
to_scale = [c for c in df.select_dtypes(include="number")
            if c != TARGET_COL and df[c].nunique() > 2]
df[to_scale] = StandardScaler().fit_transform(df[to_scale])
summary["standardized_columns"] = to_scale

# 11. Save cleaned data, zip, summary
df.to_csv(CLEAN_PATH, index=False)
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(CLEAN_PATH)
summary["rows_after"], summary["cols_after"] = df.shape
SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

# 12. Write README.md with real numbers
s = summary
miss = ", ".join(f"`{c}` ({n})" for c, n in s["missing_before_by_column"].items()) or "none"
outl = ", ".join(f"`{c}` ({n})" for c, n in s["outliers_capped_per_column"].items()) or "none"
cats = ", ".join(f"`{c}`" for c in s["categorical_columns_before"]) or "none"
conv = "; ".join(s["dtype_conversions"]) or "none needed (all columns already had suitable types)"
ren = ", ".join(f"`{a}` -> `{b}`" for a, b in s["columns_renamed"].items()) or "already consistent"
tmap = s.get("target_label_mapping")
tmap_txt = f"\n   - Target label mapping: {tmap}" if tmap else ""
readme = f"""# {DATASET_NAME} - Data Preprocessing

**Name:** <your name>

## 1. Dataset Source
- Dataset: {DATASET_NAME}
- Link: {SOURCE_URL}
- Description: {DESCRIPTION}

## 2. Rows and Columns
| Stage | Rows | Columns |
|---|---|---|
| Before preprocessing | {s['rows_before']} | {s['cols_before']} |
| After preprocessing | {s['rows_after']} | {s['cols_after']} |

## 3. Problems Identified
- **Missing values:** {s['missing_before_total']} cells in total - {miss}
- **Duplicate rows:** {s['duplicates_before']}
- **Outliers (IQR method):** {outl}
- **Data types:** {conv}
- **Categorical columns needing encoding:** {cats}
- **Column names:** {ren}
- **Different feature scales:** numeric columns have very different ranges

## 4. Preprocessing Techniques Applied
1. **Renamed columns** to lowercase snake_case.
2. **Corrected data types** (text to numeric / datetime where applicable).
3. **Removed duplicates** with `drop_duplicates()` ({s['duplicates_removed']} removed).
4. **Handled missing values:** median for numeric columns, mode for categorical columns, columns with more than {DROP_COL_MISSING_PCT}% missing dropped.
5. **Treated outliers** with the IQR method: values outside Q1 - {IQR_FACTOR}*IQR and Q3 + {IQR_FACTOR}*IQR were capped.
6. **Encoded categorical variables:** one-hot encoding for {s['one_hot_encoded'] or 'none'}, label encoding for {s['label_encoded'] or 'none'}.{tmap_txt}
7. **Standardized numeric features** with StandardScaler (z-score): {s['standardized_columns']}.

## 5. Final Cleaned Dataset
- File: `cleaned_data_set.csv` (also provided as `cleaned_data_set.zip`)
- {s['rows_after']} rows x {s['cols_after']} columns, {s['missing_after']} missing values, no duplicates, all columns numeric.

## 6. Files in this Repository
| File | Description |
|---|---|
| `raw_data_set.csv` | Raw dataset (UCI Wine Recognition dataset, as distributed in scikit-learn; no cleaning applied) |
| `cleaned_data_set.csv` / `cleaned_data_set.zip` | Dataset after preprocessing |
| `code.py` | Python preprocessing code |
| `preprocessing_summary.json` | Before/after statistics produced by the code |
| `README.md` | This file |

## 7. How to Run
```bash
pip install pandas numpy scikit-learn
python code.py
```
"""
README_PATH.write_text(readme)
print("Cleaned shape:", df.shape)
print(json.dumps(summary, indent=2))
print("\nDone: cleaned_data_set.csv, cleaned_data_set.zip, preprocessing_summary.json, README.md")

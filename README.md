# Wine Recognition Dataset - Data Preprocessing

**Name:** <your name>

## 1. Dataset Source
- Dataset: Wine Recognition Dataset
- Link: https://archive.ics.uci.edu/dataset/109/wine
- Description: Results of a chemical analysis of wines grown in the same region of Italy from three different cultivars (13 numeric measurements such as alcohol, malic acid, ash, magnesium, flavanoids, colour intensity, proline). Copy used here is the one distributed with scikit-learn.

## 2. Rows and Columns
| Stage | Rows | Columns |
|---|---|---|
| Before preprocessing | 178 | 14 |
| After preprocessing | 178 | 14 |

## 3. Problems Identified
- **Missing values:** 0 cells in total - none
- **Duplicate rows:** 0
- **Outliers (IQR method):** `malic_acid` (3), `ash` (3), `alcalinity_of_ash` (4), `magnesium` (4), `proanthocyanins` (2), `color_intensity` (4), `hue` (1)
- **Data types:** none needed (all columns already had suitable types)
- **Categorical columns needing encoding:** `Cultivar`
- **Column names:** `Cultivar` -> `cultivar`, `od280/od315_of_diluted_wines` -> `od280_od315_of_diluted_wines`
- **Different feature scales:** numeric columns have very different ranges

## 4. Preprocessing Techniques Applied
1. **Renamed columns** to lowercase snake_case.
2. **Corrected data types** (text to numeric / datetime where applicable).
3. **Removed duplicates** with `drop_duplicates()` (0 removed).
4. **Handled missing values:** median for numeric columns, mode for categorical columns, columns with more than 50% missing dropped.
5. **Treated outliers** with the IQR method: values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR were capped.
6. **Encoded categorical variables:** one-hot encoding for none, label encoding for ['cultivar'].
   - Target label mapping: {0: 'cultivar_1', 1: 'cultivar_2', 2: 'cultivar_3'}
7. **Standardized numeric features** with StandardScaler (z-score): ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280_od315_of_diluted_wines', 'proline'].

## 5. Final Cleaned Dataset
- File: `cleaned_data_set.csv` (also provided as `cleaned_data_set.zip`)
- 178 rows x 14 columns, 0 missing values, no duplicates, all columns numeric.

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

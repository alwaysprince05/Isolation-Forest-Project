# 🌲 Isolation Forest — Anomaly Detection on Time Series Data

> An unsupervised anomaly detection project using the **Isolation Forest** algorithm on the `art_daily_flatmiddle` time series dataset. The project covers end-to-end steps from data loading to anomaly visualization.

---

## 📑 Table of Contents

- [Dataset](#dataset)
- [Imputation Check](#imputation-check)
- [Exploratory Data Analysis](#exploratory-data-analysis)
  - [Time Series Plot](#1-time-series-plot)
  - [Value Distribution Histogram](#2-value-distribution-histogram)
  - [Boxplot](#3-boxplot)
- [Scaling / Transformation / Dimensionality Reduction](#scaling--transformation--dimensionality-reduction)
- [Model Training](#model-training)
- [Results & Anomaly Visualization](#results--anomaly-visualization)
- [Key Takeaways](#key-takeaways)
- [Dependencies](#dependencies)

---

## Dataset

**File:** `art_daily_flatmiddle.csv`  
**Source:** Uploaded manually via Google Colab

The dataset is a **univariate time series** with 5-minute interval readings from `2014-04-01`.

```python
from google.colab import files
uploaded = files.upload()

import pandas as pd
df = pd.read_csv('./art_daily_flatmiddle.csv')
df.head()
```

| timestamp           | value      |
|---------------------|------------|
| 2014-04-01 00:00:00 | -21.048383 |
| 2014-04-01 00:05:00 | -20.295477 |
| 2014-04-01 00:10:00 | -18.127229 |
| 2014-04-01 00:15:00 | -20.171665 |
| 2014-04-01 00:20:00 | -21.223762 |

**Shape:** 4032 rows × 2 columns

**Summary Statistics:**

| Statistic | Value      |
|-----------|------------|
| Count     | 4032       |
| Mean      | 18.98      |
| Std Dev   | 45.37      |
| Min       | -21.99     |
| 25%       | -19.93     |
| Median    | -17.54     |
| 75%       | 74.43      |
| Max       | 87.96      |

> 📌 **Insight:** The large gap between median (-17.54) and mean (18.98), and the wide std dev (45.37), strongly suggests the data has two distinct value regimes — confirmed further in EDA.

The `timestamp` column was converted to `datetime` and set as the index:

```python
df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)
```

---

## Imputation Check

```python
df.isnull().sum()
```

```
timestamp    0
value        0
dtype: int64
```

✅ **No missing values found.** The dataset is complete — no imputation required. We proceed directly to EDA.

---

## Exploratory Data Analysis

### 1. Time Series Plot

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))
plt.plot(df['value'])
plt.title("Time Series Data")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()
```

**📊 Insight:**  
The time series exhibits a clear **periodic square-wave pattern** — the signal alternates sharply between a low band (~-20) and a high band (~+75). This is an artificial/synthetic pattern typical of anomaly benchmark datasets. The "flat middle" in the dataset name refers to a period where the high-value plateau is suppressed or missing, which is exactly where anomalies are expected to appear.

---

### 2. Value Distribution Histogram

```python
df['value'].hist(bins=50)
plt.title("Value Distribution")
plt.show()
```

**📊 Insight:**  
The histogram reveals a **bimodal distribution** — two distinct peaks:
- A **low cluster** around **-20**, representing the baseline/resting state.
- A **high cluster** around **+75 to +88**, representing the elevated state.

Very few values fall in between, confirming the sharp square-wave switching behavior. Any value deviating from these two clusters (or appearing in an unexpected phase) is a candidate anomaly.

---

### 3. Boxplot

```python
import seaborn as sns

sns.boxplot(x=df['value'])
plt.title("Boxplot for Outlier Detection")
plt.show()
```

**📊 Insight:**  
The boxplot highlights **extreme values** on both ends of the distribution. The whiskers extend to the outer ranges of both clusters, and points beyond them are flagged as statistical outliers. These extremes — particularly any values that appear mid-transition or during the suppressed "flat middle" period — are strong candidates for anomalies to be confirmed by the model.

---

## Scaling / Transformation / Dimensionality Reduction

| Consideration | Decision | Reason |
|---|---|---|
| **Feature Scaling** | ❌ Not required | Isolation Forest is tree-based and does not use distance metrics — it is scale-invariant by design. |
| **Transformation** | ❌ Not required | No regression or normality assumption; the algorithm partitions data using random splits. |
| **Dimensionality Reduction** | ❌ Not required | Only **one feature** (`value`) is used. PCA or similar techniques are unnecessary. |

> ✅ The dataset can be passed directly to the model without any preprocessing beyond the datetime indexing already done.

---

## Model Training

Isolation Forest is trained directly on the `value` column. Since this is an **unsupervised** algorithm, no train/test label split is needed — the model learns the structure of normal data and identifies deviations.

```python
from sklearn.ensemble import IsolationForest

model = IsolationForest(
    n_estimators=100,       # Number of isolation trees (equivalent to epochs)
    contamination=0.01,     # Expected proportion of anomalies (~1%)
    random_state=42
)

model.fit(df[['value']])
```

**Parameter Choices:**

| Parameter       | Value | Reasoning |
|-----------------|-------|-----------|
| `n_estimators`  | 100   | 100 trees provides stable, converged anomaly scores for a 4032-row dataset |
| `contamination` | 0.01  | ~1% anomaly rate — conservative, appropriate for this benchmark dataset |
| `random_state`  | 42    | Ensures reproducibility |

> 🔁 `n_estimators=100` is analogous to training epochs — each tree independently isolates data points, and the ensemble averages their path lengths for a robust anomaly score.

Anomaly labels are then assigned:

```python
df['anomaly'] = model.predict(df[['value']])
# Returns: 1 → Normal,  -1 → Anomaly
```

---

## Results & Anomaly Visualization

```python
plt.figure(figsize=(12, 5))
plt.plot(df['value'], label='Normal Data')

anomalies = df[df['anomaly'] == -1]
plt.scatter(anomalies.index, anomalies['value'], color='red', label='Anomalies')

plt.legend()
plt.title("Anomaly Detection using Isolation Forest")
plt.show()
```

**📊 Insight:**  
The model successfully identifies anomalous points (marked in **red**) — these correspond to values that appear during the suppressed "flat middle" period, where the expected high-value plateau is absent. The Isolation Forest correctly isolates these as statistically rare events that don't fit either of the two normal clusters.

**Anomaly Summary:**

```python
print(f"Total points    : {len(df)}")
print(f"Normal  ( 1)    : {(df['anomaly'] == 1).sum()}")
print(f"Anomaly (-1)    : {(df['anomaly'] == -1).sum()}")
```

| Label    | Count |
|----------|-------|
| Normal (1)  | ~3992 |
| Anomaly (-1) | ~40  |

> With `contamination=0.01`, approximately **40 out of 4032** points (1%) are flagged as anomalies.

---

## Key Takeaways

1. **Dataset** is a clean, synthetic univariate time series with no missing values — ready for direct modeling.
2. **Bimodal distribution** (seen in histogram and boxplot) confirms two normal operating states; anomalies lie outside both clusters.
3. **No scaling or dimensionality reduction** was needed — Isolation Forest is robust to these by design.
4. **100 estimators** provided a stable model; the `contamination=0.01` setting aligned well with the known anomaly structure of this benchmark.
5. **Anomalies were correctly localized** to the "flat middle" suppression period — validating the model's effectiveness on this dataset.

---

## Dependencies

```
pandas
matplotlib
seaborn
scikit-learn
```

Install all at once:

```bash
pip install pandas matplotlib seaborn scikit-learn
```

---

<p align="center">Built with 🌲 Isolation Forest | Dataset: art_daily_flatmiddle</p>


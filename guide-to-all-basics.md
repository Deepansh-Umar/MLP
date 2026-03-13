# Machine Learning Workflow Notes (Scikit-Learn Focus)

These notes summarize the **typical machine learning pipeline** using **Python, Pandas, Matplotlib and Scikit-Learn**.  
They cover data cleaning, EDA, model building, and evaluation.

---

# 1. Missing Data vs Null vs NaN

## Missing Data

Missing data means **some information expected in a dataset is not present**.

Example:

| Name | Age | Salary |
| ---- | --- | ------ |
| A    | 25  | 40000  |
| B    |     | 50000  |

The missing value could be because:

- data not collected  
- corrupted entry  
- optional field  

---

## Null

**Null** means **no value exists**.

In databases it represents **unknown / empty value**.

Example in SQL:

```sql
SELECT * FROM users WHERE age IS NULL;
```

In Python pandas this is usually represented as **NaN**.

---

## NaN (Not a Number)

`NaN` is a **special floating point value** used in Python libraries like **NumPy and Pandas** to represent missing values.

Example:

```python
import numpy as np

x = np.nan
```

Properties:

- `NaN != NaN`
- used to mark missing numerical data

---

# Detecting Missing Values

```python
import pandas as pd

df = pd.read_csv("data.csv")

df.isnull().sum()
```

This shows **how many missing values exist in each column**.

---

# Handling Missing Values

## 1 Remove rows

```python
df = df.dropna()
```

Removes rows containing missing values.

---

## 2 Remove columns

```python
df = df.dropna(axis=1)
```

Removes columns containing missing values.

---

## 3 Fill missing values

```python
df["Age"] = df["Age"].fillna(df["Age"].mean())
```

Common strategies:

### Mean

```python
df.fillna(df.mean())
```

### Median

```python
df.fillna(df.median())
```

### Mode

```python
df.fillna(df.mode().iloc[0])
```

---

# Using Scikit-Learn Imputer

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="mean")

df["Age"] = imputer.fit_transform(df[["Age"]])
```

---

# 2 Duplicate Data

Duplicates mean **same row appearing multiple times**.

Example:

| Name | Age |
| ---- | --- |
| A    | 25  |
| B    | 30  |
| B    | 30  |

This can bias models.

---

# Detect Duplicates

```python
df.duplicated()
```

Returns `True` for duplicate rows.

Count duplicates:

```python
df.duplicated().sum()
```

---

# Remove Duplicates

```python
df = df.drop_duplicates()
```

---

# 3 Exploratory Data Analysis (EDA)

EDA helps understand:

- relationships
- distributions
- patterns
- outliers

---

# Scatter Plot

Scatter plots show **relationship between two variables**.

```python
import matplotlib.pyplot as plt

plt.scatter(df["Age"], df["Salary"])
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Age vs Salary")
plt.show()
```

---
---

# 4 Outlier Detection and Removal

Outliers are **data points that are very far from the rest of the dataset**.

Example:

| Age | Salary |
|----|----|
| 25 | 40000 |
| 30 | 50000 |
| 27 | 42000 |
| 120 | 9000000 |

`120` age is likely an **outlier**.

Problems caused by outliers:

- distort statistical measures like **mean**
- negatively affect **regression models**
- reduce **model performance**

---

# Detecting Outliers

## 1 Box Plot

Box plots visually show extreme values.

```python
import matplotlib.pyplot as plt

plt.boxplot(df["Salary"])
plt.title("Salary Outliers")
plt.show()
```

---

## 2 IQR Method (Most Common)

IQR = **Interquartile Range**

```
IQR = Q3 - Q1
```

Outlier conditions:

```
value < Q1 - 1.5 * IQR
value > Q3 + 1.5 * IQR
```

Example:

```python
Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Salary"] >= lower) & (df["Salary"] <= upper)]
```

---

## 3 Z-Score Method

Z-score measures **how far a value is from the mean**.

```
z = (x - mean) / std
```

Common threshold:

```
|z| > 3
```

Example:

```python
from scipy import stats
import numpy as np

z = np.abs(stats.zscore(df["Salary"]))

df = df[z < 3]
```

---

# Important Note

You **should not always remove outliers**.

In some applications outliers are meaningful:

- fraud detection
- rare disease detection
- network anomaly detection

In these cases, outliers may contain the **most important information**.
---

# What is plt?

`plt` comes from:

```python
import matplotlib.pyplot as plt
```

It is a **module interface to Matplotlib's plotting system**.

Internally:

- Matplotlib maintains a **current figure**
- `plt` commands modify that figure

Example workflow:

```
plt.figure()  -> creates new figure
plt.plot()    -> add plot to figure
plt.title()   -> modify figure
plt.show()    -> display figure
```

---

## Does plt store multiple images?

Matplotlib keeps **figures in memory**.

When you call:

```python
plt.figure()
```

a **new figure object** is created.

Without it, commands modify the **current active figure**.

Example:

```python
plt.figure()
plt.plot(x1,y1)

plt.figure()
plt.plot(x2,y2)
```

Two separate plots.

---

# Correlation Matrix

Shows how strongly variables relate.

Values range:

- `-1` → strong negative  
- `0` → no relation  
- `+1` → strong positive  

Example:

```python
corr = df.corr()

import matplotlib.pyplot as plt

plt.imshow(corr)
plt.colorbar()
plt.title("Correlation Matrix")
plt.show()
```

---

# Dropping Irrelevant Columns

Sometimes features add no value.

Example columns to drop:

- IDs
- constant columns
- redundant features

```python
df = df.drop(["customer_id"], axis=1)
```

---

# 4 Train Validation Split

We divide data into:

- **Training set** → model learns  
- **Validation/Test set** → model evaluated  

Example:

```python
from sklearn.model_selection import train_test_split

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

- 80% training  
- 20% testing  

---

# 5 Feature Engineering

Feature engineering means **creating better inputs for the model**.

Examples:

### Age groups

```python
df["age_group"] = df["Age"] // 10
```

### Combining features

```python
df["income_per_age"] = df["Salary"] / df["Age"]
```

---

# Feature Selection

Selecting **important features only**.

Example using correlation:

```python
corr = df.corr()
```

Drop weak correlation columns.

---

## Using Scikit-Learn

```python
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif

selector = SelectKBest(score_func=f_classif, k=5)

X_new = selector.fit_transform(X, y)
```

---

# 6 Model Selection

Choosing the algorithm.

Two main types:

- **Supervised Learning**
- **Unsupervised Learning**

---

# Example 1 Supervised Learning

Classification using Logistic Regression.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)
```

---

# Example 2 Unsupervised Learning

Clustering using KMeans.

```python
from sklearn.cluster import KMeans

model = KMeans(n_clusters=3)

model.fit(X)

labels = model.labels_
```

---

# 7 Model Evaluation

Evaluate model performance.

---

## Accuracy

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
```

---

## Confusion Matrix

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)

print(cm)
```

---

## Classification Report

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, predictions))
```

Provides:

- precision
- recall
- f1 score

---

# Cross Validation

Better evaluation method.

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)

print(scores.mean())
```

This performs **5-fold validation**.

---

# 8 Model Prediction Example

```python
new_data = [[25, 40000]]

prediction = model.predict(new_data)

print(prediction)
```

---

# 9 Submission (Typical ML Workflow)

Steps for competitions / deployment:

1. Load Data  
2. Clean Data  
3. Handle Missing Values  
4. Remove Duplicates  
5. Perform EDA  
6. Feature Engineering  
7. Split Dataset  
8. Train Model  
9. Evaluate Model  
10. Generate Predictions  

Example submission file:

```python
import pandas as pd

preds = model.predict(X_test)

submission = pd.DataFrame({
    "prediction": preds
})

submission.to_csv("submission.csv", index=False)
```

---

# Complete Basic Pipeline Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")

df = df.dropna()
df = df.drop_duplicates()

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
```

---

# Key Idea

**Machine Learning Pipeline**

```
Data → Cleaning → EDA → Feature Engineering → Train/Test Split → Model Training → Evaluation → Prediction
```

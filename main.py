
# ==========================================
# TASK 1: LOAD AND EXPLORE THE DATA
# Dataset: Breast Cancer Wisconsin (Diagnostic)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load dataset from UCI
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

features = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points",
    "symmetry", "fractal_dimension"
]

columns = ["ID", "Diagnosis"] + [
    f"{feature}_{stat}"
    for feature in features
    for stat in ["mean", "se", "worst"]
]

df = pd.read_csv(url, header=None, names=columns)

# 2. Basic dataset information
print("========== DATASET INFORMATION ==========")
print("Dataset Shape:", df.shape)
print("\nColumn Names:\n", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nFirst 10 Rows:\n", df.head(10))

# 3. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 4. Statistical analysis
numeric_data = df.drop(columns=["ID"])

print("\n========== STATISTICAL SUMMARY ==========")
print("Mean:\n", numeric_data.drop(columns=["Diagnosis"]).mean())
print("\nMedian:\n", numeric_data.drop(columns=["Diagnosis"]).median())
print("\nStandard Deviation:\n",
      numeric_data.drop(columns=["Diagnosis"]).std())

# 5. Target distribution
print("\n========== TARGET VALUE COUNTS ==========")
print(df["Diagnosis"].value_counts())

# 6. Professional visualizations
fig, axes = plt.subplots(1, 3, figsize=(19, 5))

# Chart 1: Target distribution
counts = df["Diagnosis"].value_counts()
axes[0].bar(counts.index, counts.values)
axes[0].set_title("Diagnosis Distribution")
axes[0].set_xlabel("Diagnosis")
axes[0].set_ylabel("Number of Samples")

# Chart 2: Feature histogram
axes[1].hist(df["radius_mean"], bins=25, edgecolor="black")
axes[1].set_title("Radius Mean Distribution")
axes[1].set_xlabel("Radius Mean")
axes[1].set_ylabel("Frequency")

# Chart 3: Feature relationship
for diagnosis in df["Diagnosis"].unique():
    subset = df[df["Diagnosis"] == diagnosis]
    axes[2].scatter(
        subset["radius_mean"],
        subset["texture_mean"],
        label=diagnosis,
        alpha=0.65
    )

axes[2].set_title("Radius vs Texture")
axes[2].set_xlabel("Radius Mean")
axes[2].set_ylabel("Texture Mean")
axes[2].legend(title="Diagnosis")

plt.tight_layout()
plt.show()

print("\nTASK 1 COMPLETED SUCCESSFULLY.")

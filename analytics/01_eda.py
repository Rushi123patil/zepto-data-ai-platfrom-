import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("charts", exist_ok=True)

# ==============================================================================
# TASK 1: Single Dataset Load, Profiling & Offline Fallback
# ==============================================================================
df_raw = sns.load_dataset("titanic")

# Immediately save the one-and-only raw load as the committed offline fallback
df_raw.to_csv("titanic.csv", index=False)

print("=== SHAPE ===")
print(df_raw.shape)

print("\n=== INFO ===")
df_raw.info()

print("\n=== DESCRIBE ===")
print(df_raw.describe(include="all"))

print("\n=== MISSING VALUE PERCENTAGES ===")
missing_pct = (df_raw.isna().mean() * 100).round(2)
missing_affected = missing_pct[missing_pct > 0].sort_values(ascending=False)
for col, pct in missing_affected.items():
    print(f"{col}: {pct}% ({df_raw[col].isna().sum()} / {len(df_raw)})")

# ==============================================================================
# TASK 2: Missing-Value Handling Using Threshold Rule
# ==============================================================================
df = df_raw.copy()

# 1. Under 5% missing -> drop those rows:
#    embarked (0.22%, 2 rows) and embark_town (0.22%, 2 rows)
df = df.dropna(subset=["embarked", "embark_town"]).copy()

# 2. 5% - 30% missing -> impute:
#    age (19.87%, 177 rows) -> median imputation (robust to right-skewed age outliers)
df["age"] = df["age"].fillna(df["age"].median())

# 3. Over 30% missing -> encode 'Missing' as its own category:
#    deck (77.22%, 688 rows) -> convert Categorical to string and fill NaN with 'Missing'
df["deck"] = df["deck"].astype(str).replace("nan", "Missing")

print("\nRemaining missing values after Task 2 cleaning:", df.isna().sum().sum())

# ==============================================================================
# TASK 3: Univariate Analysis (IQR Outliers & Skewness of Fare)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

sns.histplot(df["age"], kde=True, ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Distribution of Age")

sns.boxplot(x=df["age"], ax=axes[0, 1], color="steelblue")
axes[0, 1].set_title("Box Plot of Age")

sns.histplot(df["fare"], kde=True, ax=axes[1, 0], color="darkorange")
axes[1, 0].set_title("Distribution of Fare")

sns.boxplot(x=df["fare"], ax=axes[1, 1], color="darkorange")
axes[1, 1].set_title("Box Plot of Fare")

plt.tight_layout()
plt.savefig("charts/01_univariate_age_fare.png", dpi=150)
plt.close()

def count_iqr_outliers(series: pd.Series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = series[(series < lower) | (series > upper)]
    return len(outliers), round(lower, 2), round(upper, 2)

age_out, age_lo, age_hi = count_iqr_outliers(df["age"])
fare_out, fare_lo, fare_hi = count_iqr_outliers(df["fare"])

print(f"\n=== IQR OUTLIER COUNTS ===")
print(f"Age  -> Outliers: {age_out} (bounds: [{age_lo}, {age_hi}])")
print(f"Fare -> Outliers: {fare_out} (bounds: [{fare_lo}, {fare_hi}])")

fare_mean = df["fare"].mean()
fare_median = df["fare"].median()
fare_mode = df["fare"].mode()[0]
print(f"\n=== FARE SKEWNESS METRICS ===")
print(f"Mean: {fare_mean:.2f} | Median: {fare_median:.2f} | Mode: {fare_mode:.2f}")
print("Ordering: Mean > Median > Mode -> Right-skewed (positively skewed)")

# ==============================================================================
# TASK 4: Bivariate Analysis (Boolean Masking & 6x6 Correlation Heatmap)
# ==============================================================================
print("\n=== BIVARIATE SURVIVAL RATES (BOOLEAN MASKING) ===")
# (a) By sex
for s in ["female", "male"]:
    rate = df.loc[df["sex"] == s, "survived"].mean() * 100
    print(f"Sex = {s:6s} -> Survival Rate: {rate:.2f}%")

# (b) By pclass
for c in [1, 2, 3]:
    rate = df.loc[df["pclass"] == c, "survived"].mean() * 100
    print(f"Pclass = {c}   -> Survival Rate: {rate:.2f}%")

# (c) By sex & pclass combined
for s in ["female", "male"]:
    for c in [1, 2, 3]:
        mask = (df["sex"] == s) & (df["pclass"] == c)
        rate = df.loc[mask, "survived"].mean() * 100
        print(f"Sex = {s:6s} & Pclass = {c} -> Survival Rate: {rate:.2f}%")

# Exact 6x6 correlation matrix (excluding derived booleans adult_male and alone)
corr_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("6x6 Correlation Matrix of Independent Numeric Features")
plt.tight_layout()
plt.savefig("charts/02_correlation_heatmap.png", dpi=150)
plt.close()

# Rank off-diagonal pairs by absolute correlation
pairs = []
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        pairs.append((corr_cols[i], corr_cols[j], corr_matrix.iloc[i, j], abs(corr_matrix.iloc[i, j])))
pairs.sort(key=lambda x: x[3], reverse=True)
print("\n=== TOP TWO OFF-DIAGONAL CORRELATIONS ===")
for f1, f2, val, _ in pairs[:2]:
    print(f"{f1} vs {f2}: r = {val:.4f}")

# ==============================================================================
# TASK 5: Multivariate Data Story (4 Distinct Charts)
# ==============================================================================
# Chart 1: Grouped Bar Chart - Survival Rate by Pclass & Sex
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="pclass", y="survived", hue="sex", errorbar=None)
plt.title("Chart 1: Survival Rate by Passenger Class and Sex")
plt.ylabel("Survival Rate")
plt.xlabel("Passenger Class")
plt.tight_layout()
plt.savefig("charts/03_multivariate_bar_pclass_sex.png", dpi=150)
plt.close()

# Chart 2: Box Plot - Age Distribution by Survival and Sex
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="survived", y="age", hue="sex")
plt.title("Chart 2: Age Distribution by Survival Status and Sex")
plt.xticks([0, 1], ["Did Not Survive (0)", "Survived (1)"])
plt.tight_layout()
plt.savefig("charts/04_multivariate_box_age_survival.png", dpi=150)
plt.close()

# Chart 3: Scatter Plot - Fare vs Age Colored by Survival and Styled by Pclass
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="age", y="fare", hue="survived", style="pclass", alpha=0.75)
plt.title("Chart 3: Fare vs. Age by Survival Status and Class")
plt.tight_layout()
plt.savefig("charts/05_multivariate_scatter_age_fare.png", dpi=150)
plt.close()

# Chart 4: Point/Bar Plot - Survival Rate by Embarkation Port and Passenger Class
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="embarked", y="survived", hue="pclass", errorbar=None)
plt.title("Chart 4: Survival Rate by Embarkation Port and Class")
plt.ylabel("Survival Rate")
plt.xlabel("Embarkation Port (C = Cherbourg, Q = Queenstown, S = Southampton)")
plt.tight_layout()
plt.savefig("charts/06_multivariate_embarked_pclass.png", dpi=150)
plt.close()

# ==============================================================================
# TASK 6: Exploratory Z-Score Standardization Check (EDA Sanity Check Only)
# ==============================================================================
df_z = df[["age", "fare"]].copy()
df_z["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
df_z["fare_z"] = (df["fare"] - df["fare"].mean()) / df["fare"].std()

print("\n=== EXPLORATORY Z-SCORE BEFORE / AFTER SUMMARY ===")
summary_z = pd.DataFrame({
    "Before Mean": [df["age"].mean(), df["fare"].mean()],
    "Before Std": [df["age"].std(), df["fare"].std()],
    "After Mean (Z)": [df_z["age_z"].mean(), df_z["fare_z"].mean()],
    "After Std (Z)": [df_z["age_z"].std(), df_z["fare_z"].std()],
}, index=["age", "fare"]).round(4)
print(summary_z)

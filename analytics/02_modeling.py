import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

os.makedirs("charts", exist_ok=True)

# ==============================================================================
# Continue from the single committed CSV fallback (no second sns.load_dataset)
# ==============================================================================
df = pd.read_csv("titanic.csv")
# Apply the same <5% row drop on embarked so target/features are aligned
df = df.dropna(subset=["embarked"]).copy()

feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target_col = "survived"

X = df[feature_cols]
y = df[target_col]

# ==============================================================================
# TASK 7: Stratified Train/Test Split FIRST (Before Any Preprocessing)
# ==============================================================================
print("=== CLASS BALANCE (SURVIVED) ===")
print(y.value_counts(normalize=True).mul(100).round(2))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# ==============================================================================
# TASK 8: Leak-Free Preprocessing via ColumnTransformer (Fit on Train Only)
# ==============================================================================
numeric_features = ["age", "fare", "sibsp", "parch"]
categorical_features = ["pclass", "sex", "embarked"]

def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ])

# ==============================================================================
# TASK 9 & 10: Train 3 Classifiers, Plot Tree, Evaluate Metrics & ROC Curves
# ==============================================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

trained_pipelines = {}
clf_results = []

plt.figure(figsize=(8, 6))

for name, clf in models.items():
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", clf),
    ])
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    clf_results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4),
        "ROC AUC": round(auc, 4),
        "Confusion Matrix": cm.tolist(),
    })

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Across All Three Classifiers")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("charts/07_roc_curves.png", dpi=150)
plt.close()

clf_eval_df = pd.DataFrame(clf_results)
print("\n=== TASK 10: CLASSIFIER EVALUATION COMPARISON ===")
print(clf_eval_df.to_string(index=False))

# Render Decision Tree with plot_tree
dt_pipe = trained_pipelines["Decision Tree"]
encoded_cat_names = (
    dt_pipe.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["encoder"]
    .get_feature_names_out(categorical_features)
)
all_feature_names = numeric_features + list(encoded_cat_names)

plt.figure(figsize=(18, 9))
plot_tree(
    dt_pipe.named_steps["classifier"],
    feature_names=all_feature_names,
    class_names=["Not Survived", "Survived"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Decision Tree Classifier Structure (max_depth=4)")
plt.tight_layout()
plt.savefig("charts/08_decision_tree_plot.png", dpi=150)
plt.close()

# ==============================================================================
# TASK 11: Imbalance Handling Comparison (Baseline vs Balanced vs SMOTE)
# ==============================================================================
imbalance_variants = {
    "Baseline (No Handling)": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "class_weight='balanced'": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "SMOTE (Train Fold Only)": ImbPipeline([
        ("preprocessor", build_preprocessor()),
        ("smote", SMOTE(random_state=42)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
}

imb_rows = []
for variant_name, pipe in imbalance_variants.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    imb_rows.append({
        "Variant": variant_name,
        "Precision": round(precision_score(y_test, preds), 4),
        "Recall": round(recall_score(y_test, preds), 4),
        "F1 Score": round(f1_score(y_test, preds), 4),
    })

print("\n=== TASK 11: IMBALANCE HANDLING COMPARISON ===")
print(pd.DataFrame(imb_rows).to_string(index=False))

# ==============================================================================
# TASK 12: Hyperparameter Tuning with GridSearchCV & OOB Score
# ==============================================================================
rf_tuning_pipe = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(oob_score=True, random_state=42)),
])

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [4, 6, 8, None],
    "classifier__max_features": ["sqrt", "log2"],
}

grid_search = GridSearchCV(
    estimator=rf_tuning_pipe,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

best_rf_pipe = grid_search.best_estimator_
best_oob = best_rf_pipe.named_steps["classifier"].oob_score_
tuned_preds = best_rf_pipe.predict(X_test)
tuned_probs = best_rf_pipe.predict_proba(X_test)[:, 1]

print("\n=== TASK 12: GRIDSEARCHCV & OOB SCORE ===")
print("Best Parameters:", grid_search.best_params_)
print(f"Best CV F1 Score: {grid_search.best_score_:.4f}")
print(f"Out-of-Bag (OOB) Score: {best_oob:.4f}")
print(
    f"Tuned RF Test -> Acc: {accuracy_score(y_test, tuned_preds):.4f}, "
    f"Prec: {precision_score(y_test, tuned_preds):.4f}, "
    f"Rec: {recall_score(y_test, tuned_preds):.4f}, "
    f"F1: {f1_score(y_test, tuned_preds):.4f}, "
    f"AUC: {roc_auc_score(y_test, tuned_probs):.4f}"
)

# ==============================================================================
# TASK 13: Regression Side-Task (Predict Fare via Multivariate Linear Regression)
# ==============================================================================
reg_num_features = ["age", "sibsp", "parch"]
reg_cat_features = ["pclass", "sex", "embarked", "survived"]

X_reg = df[reg_num_features + reg_cat_features]
y_reg = df["fare"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.20, random_state=42
)

reg_preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), reg_num_features),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), reg_cat_features),
])

reg_pipe = Pipeline([
    ("preprocessor", reg_preprocessor),
    ("regressor", LinearRegression()),
])
reg_pipe.fit(Xr_train, yr_train)
yr_pred = reg_pipe.predict(Xr_test)

mae = mean_absolute_error(yr_test, yr_pred)
rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
r2 = r2_score(yr_test, yr_pred)
n_samples = len(yr_test)
n_predictors = reg_pipe.named_steps["preprocessor"].transform(Xr_test).shape[1]
adj_r2 = 1 - ((1 - r2) * (n_samples - 1) / (n_samples - n_predictors - 1))

print("\n=== TASK 13: FARE LINEAR REGRESSION METRICS ===")
print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f} | Adjusted R2: {adj_r2:.4f}")

residuals = yr_test - yr_pred
plt.figure(figsize=(8, 5))
sns.scatterplot(x=yr_pred, y=residuals, alpha=0.7)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Fare")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot for Multivariate Linear Regression (Fare)")
plt.tight_layout()
plt.savefig("charts/09_fare_regression_residuals.png", dpi=150)
plt.close()

# ==============================================================================
# TASK 14: Combined Comparison Table (Distinct Metric Groups)
# ==============================================================================
combined_rows = [
    {
        "Model": "Logistic Regression",
        "Task Type": "Classification",
        "Accuracy": round(accuracy_score(y_test, trained_pipelines["Logistic Regression"].predict(X_test)), 4),
        "Precision": round(precision_score(y_test, trained_pipelines["Logistic Regression"].predict(X_test)), 4),
        "Recall": round(recall_score(y_test, trained_pipelines["Logistic Regression"].predict(X_test)), 4),
        "F1": round(f1_score(y_test, trained_pipelines["Logistic Regression"].predict(X_test)), 4),
        "AUC": round(roc_auc_score(y_test, trained_pipelines["Logistic Regression"].predict_proba(X_test)[:, 1]), 4),
        "MAE": "-",
        "RMSE": "-",
        "R2": "-",
        "Adj R2": "-",
    },
    {
        "Model": "Decision Tree (depth=4)",
        "Task Type": "Classification",
        "Accuracy": round(accuracy_score(y_test, trained_pipelines["Decision Tree"].predict(X_test)), 4),
        "Precision": round(precision_score(y_test, trained_pipelines["Decision Tree"].predict(X_test)), 4),
        "Recall": round(recall_score(y_test, trained_pipelines["Decision Tree"].predict(X_test)), 4),
        "F1": round(f1_score(y_test, trained_pipelines["Decision Tree"].predict(X_test)), 4),
        "AUC": round(roc_auc_score(y_test, trained_pipelines["Decision Tree"].predict_proba(X_test)[:, 1]), 4),
        "MAE": "-",
        "RMSE": "-",
        "R2": "-",
        "Adj R2": "-",
    },
    {
        "Model": "Random Forest (Tuned)",
        "Task Type": "Classification",
        "Accuracy": round(accuracy_score(y_test, tuned_preds), 4),
        "Precision": round(precision_score(y_test, tuned_preds), 4),
        "Recall": round(recall_score(y_test, tuned_preds), 4),
        "F1": round(f1_score(y_test, tuned_preds), 4),
        "AUC": round(roc_auc_score(y_test, tuned_probs), 4),
        "MAE": "-",
        "RMSE": "-",
        "R2": "-",
        "Adj R2": "-",
    },
    {
        "Model": "Multivariate Linear Regression",
        "Task Type": "Regression (Fare)",
        "Accuracy": "-",
        "Precision": "-",
        "Recall": "-",
        "F1": "-",
        "AUC": "-",
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "Adj R2": round(adj_r2, 4),
    },
]

print("\n=== TASK 14: FINAL MODEL COMPARISON TABLE ===")
print(pd.DataFrame(combined_rows).to_string(index=False))

# ==============================================================================
# TASK 15: Save Full End-to-End Pipeline & Verify Reload on Raw Unpreprocessed Input
# ==============================================================================
MODEL_PATH = "best_titanic_pipeline.joblib"
joblib.dump(best_rf_pipe, MODEL_PATH)
print(f"\nSaved complete pipeline to {MODEL_PATH}")

reloaded_pipeline = joblib.load(MODEL_PATH)

raw_new_passengers = pd.DataFrame([
    {"pclass": 1, "sex": "female", "age": 29.0, "sibsp": 0, "parch": 0, "fare": 120.0, "embarked": "C"},
    {"pclass": 3, "sex": "male", "age": np.nan, "sibsp": 1, "parch": 0, "fare": 7.85, "embarked": "S"},
])

preds_new = reloaded_pipeline.predict(raw_new_passengers)
probs_new = reloaded_pipeline.predict_proba(raw_new_passengers)[:, 1]
for i, (pred, prob) in enumerate(zip(preds_new, probs_new)):
    print(f"Raw Sample {i+1} -> Predicted Survived: {pred} (Probability: {prob:.3f})")

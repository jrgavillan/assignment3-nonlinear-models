#!/usr/bin/env python3
"""
Assignment 3 — Non-Linear Models (Regularization + PCR)

Author: Jorge Gavillan
Course: DDS 8555 Predictive Analysis
Date: 2025-11-02

"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ML imports
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score

import matplotlib.pyplot as plt

# -------------------------------------------------------------
TRAIN_PATH = Path(r"C:/Users/jrgav/OneDrive/Desktop/Data Science PhD/DDS 8555/train.csv")
TEST_PATH  = Path(r"C:/Users/jrgav/OneDrive/Desktop/Data Science PhD/DDS 8555/test.csv")
TARGET_COL = "Rings"   # Your competition target variable
OUTPUT_DIR = Path(r"C:/Users/jrgav/OneDrive/Desktop/Data Science PhD/DDS 8555/outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
# -------------------------------------------------------------


def detect_columns(df, target):
    categorical = [c for c in df.columns if df[c].dtype == 'object' and c != target]
    numeric = [c for c in df.columns if c not in categorical + [target]]
    return categorical, numeric


def build_preprocessing(categorical, numeric):
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ],
        remainder="drop"
    )


def plot_residuals(y, yhat, out_path, title):
    resid = y - yhat
    plt.figure()
    plt.scatter(yhat, resid)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.title(title)
    plt.savefig(out_path)
    plt.close()


def qq_plot(y, yhat, out_path):
    try:
        from scipy import stats
        resid = y - yhat
        plt.figure()
        stats.probplot(resid, dist='norm', plot=plt)
        plt.title("QQ Plot")
        plt.savefig(out_path)
        plt.close()
    except:
        print("SciPy not installed → QQ plot skipped.")

# Load data
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

categorical_cols, numeric_cols = detect_columns(train, TARGET_COL)

X = train.drop(columns=[TARGET_COL])
y = train[TARGET_COL]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocess = build_preprocessing(categorical_cols, numeric_cols)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

#  REGULARIZED MODELS
# Ridge
ridge = Pipeline([
    ("prep", preprocess),
    ("model", RidgeCV(alphas=np.logspace(-3, 3, 50), cv=cv))
])

# Lasso
lasso = Pipeline([
    ("prep", preprocess),
    ("model", LassoCV(cv=cv, n_alphas=200, random_state=42, max_iter=10000))
])

# ElasticNet
enet = Pipeline([
    ("prep", preprocess),
    ("model", ElasticNetCV(cv=cv, l1_ratio=np.linspace(0.1, 0.9, 9),
                           n_alphas=200, random_state=42, max_iter=10000))
])

regularized_models = {
    "Ridge": ridge,
    "Lasso": lasso,
    "ElasticNet": enet
}

reg_results = {}

for name, model in regularized_models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    rmse = np.sqrt(mean_squared_error(y_valid, preds))
    r2 = r2_score(y_valid, preds)
    reg_results[name] = (rmse, r2, model)

# Get best regularized model by RMSE
best_reg_name = min(reg_results, key=lambda n: reg_results[n][0])
best_reg_model = reg_results[best_reg_name][2]

# PRINCIPAL COMPONENTS REGRESSION (PCR)
pcr = Pipeline([
    ("prep", preprocess),
    ("pca", PCA()),
    ("lr", LinearRegression())
])

# Determine PCA component max
preprocess.fit(X)
n_features = preprocess.transform(X[:5]).shape[1]
param_grid = {"pca__n_components": list(range(2, min(40, n_features), 2))}

gs = GridSearchCV(pcr, param_grid, cv=cv, scoring="neg_root_mean_squared_error")
gs.fit(X_train, y_train)

best_pcr_model = gs.best_estimator_

pcr_pred = best_pcr_model.predict(X_valid)
pcr_rmse = np.sqrt(mean_squared_error(y_valid, pcr_pred))
pcr_r2 = r2_score(y_valid, pcr_pred)


# SAVE VALIDATION RESULTS
summary = pd.DataFrame([
    {"Model": best_reg_name, "RMSE": reg_results[best_reg_name][0], "R²": reg_results[best_reg_name][1]},
    {"Model": "PCR", "RMSE": pcr_rmse, "R²": pcr_r2}
])
summary.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
print(summary)


# Diagnostics (Residuals + QQ)
reg_pred = best_reg_model.predict(X_valid)

plot_residuals(y_valid, reg_pred, OUTPUT_DIR / "residuals_regularized.png",
               f"Residual Plot — {best_reg_name}")
plot_residuals(y_valid, pcr_pred, OUTPUT_DIR / "residuals_pcr.png",
               "Residual Plot — PCR")

qq_plot(y_valid, reg_pred, OUTPUT_DIR / "qq_regularized.png")
qq_plot(y_valid, pcr_pred, OUTPUT_DIR / "qq_pcr.png")


# FINAL FIT on FULL DATA + KAGGLE SUBMISSIONS
best_reg_model.fit(X, y)
best_pcr_model.fit(X, y)

test_pred_reg = best_reg_model.predict(test)
test_pred_reg = np.maximum(test_pred_reg, 0)

test_pred_pcr = best_pcr_model.predict(test)
test_pred_pcr = np.maximum(test_pred_pcr, 0)  

# ID handling
id_col = None
for c in ["Id", "ID", "id"]:
    if c in test.columns:
        id_col = c

# Regularized submission
sub_reg = pd.DataFrame()
sub_reg["id"] = test[id_col] if id_col else np.arange(len(test_pred_reg))
sub_reg[TARGET_COL] = test_pred_reg
sub_reg.to_csv(OUTPUT_DIR / "submission_regularized.csv", index=False)

# PCR submission
sub_pcr = pd.DataFrame()
sub_pcr["id"] = test[id_col] if id_col else np.arange(len(test_pred_pcr))
sub_pcr[TARGET_COL] = test_pred_pcr
sub_pcr.to_csv(OUTPUT_DIR / "submission_pcr.csv", index=False)


print("\ All done!")
print(f"Outputs saved to: {OUTPUT_DIR}")
print("- submission_regularized.csv")
print("- submission_pcr.csv")
print("- validation_summary.csv")
print("- residuals_regularized.png, residuals_pcr.png")
print("- qq_regularized.png, qq_pcr.png")
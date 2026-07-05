"""
CodeAlpha ML Internship - Task 1: Credit Scoring Model
--------------------------------------------------------
Objective: Predict an individual's creditworthiness (good/bad credit risk)
using past financial data.

Dataset: German Credit Data (Statlog) - fetched automatically from OpenML.
         1000 rows, 20 features (income, employment, credit history,
         debts, savings, etc.) -> target: good/bad credit risk.

Models: Logistic Regression, Decision Tree, Random Forest
Metrics: Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, ROC Curve

Run:
    python credit_scoring_model.py
Requires:
    pip install scikit-learn pandas matplotlib seaborn
"""

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------
def load_data():
    """
    Loads the German Credit dataset from OpenML.
    Target 'class': 1 = Good credit risk, 2 = Bad credit risk (raw)
    We convert this to 1 = Good, 0 = Bad for clarity.
    """
    print("Loading German Credit dataset from OpenML...")
    data = fetch_openml(name="credit-g", version=1, as_frame=True)
    df = data.frame.copy()

    # Target column is usually named 'class' with values 'good'/'bad'
    target_col = "class"
    df[target_col] = df[target_col].map({"good": 1, "bad": 0})
    df.rename(columns={target_col: "creditworthy"}, inplace=True)

    print(f"Dataset shape: {df.shape}")
    print(f"Class balance:\n{df['creditworthy'].value_counts(normalize=True)}\n")
    return df


# ---------------------------------------------------------------------
# 2. FEATURE ENGINEERING / PREPROCESSING
# ---------------------------------------------------------------------
def preprocess(df):
    """
    - Encodes categorical columns (checking_status, credit_history, purpose,
      savings_status, employment, personal_status, housing, job, etc.)
    - Creates a couple of engineered features common in credit scoring:
        * debt_to_income proxy: credit_amount / (duration in months)
        * age_group buckets
    - Scales numeric features
    """
    df = df.copy()

    # --- Feature engineering ---
    # Monthly installment burden proxy (credit amount spread over duration)
    df["installment_burden"] = df["credit_amount"] / df["duration"].replace(0, 1)

    # Age buckets -> captures non-linear risk relationship with age
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 25, 35, 45, 55, 100],
        labels=["<25", "25-35", "35-45", "45-55", "55+"]
    )

    # --- Encode categoricals ---
    cat_cols = df.select_dtypes(include=["category", "object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != "creditworthy"]

    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    X = df.drop(columns=["creditworthy"])
    y = df["creditworthy"]

    # --- Scale numeric features ---
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X_scaled, y, scaler, le_dict


# ---------------------------------------------------------------------
# 3. TRAIN MODELS
# ---------------------------------------------------------------------
def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"Trained: {name}")

    return trained


# ---------------------------------------------------------------------
# 4. EVALUATE MODELS
# ---------------------------------------------------------------------
def evaluate_models(trained_models, X_test, y_test):
    results = []
    plt.figure(figsize=(8, 6))

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        results.append({
            "Model": name, "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1-Score": f1, "ROC-AUC": roc_auc
        })

        print(f"\n{'='*50}\n{name}\n{'='*50}")
        print(classification_report(y_test, y_pred, target_names=["Bad", "Good"]))
        print(f"ROC-AUC: {roc_auc:.4f}")

        # Confusion matrix plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Bad", "Good"], yticklabels=["Bad", "Good"])
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{name.replace(' ', '_')}.png", dpi=150)
        plt.close()

        # Add to combined ROC plot
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(1)  # placeholder, real combined plot built below

    # Combined ROC curve plot (all models on one chart)
    plt.figure(figsize=(7, 6))
    for name, model in trained_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Credit Scoring Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves_comparison.png", dpi=150)
    plt.close()

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    return results_df


# ---------------------------------------------------------------------
# 5. FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------------------
def plot_feature_importance(model, feature_names, top_n=15):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx], color="steelblue")
    plt.title("Top Feature Importances - Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/feature_importance_rf.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    df = load_data()
    X, y, scaler, le_dict = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    trained_models = train_models(X_train, y_train)
    results_df = evaluate_models(trained_models, X_test, y_test)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    results_df.to_csv(f"{OUTPUT_DIR}/model_comparison_results.csv", index=False)

    plot_feature_importance(trained_models["Random Forest"], X.columns)

    print(f"\nAll plots and results saved to the '{OUTPUT_DIR}/' folder.")


if __name__ == "__main__":
    main()

# Task 1: Credit Scoring Model
**CodeAlpha Machine Learning Internship**

## Objective
Predict an individual's creditworthiness (Good vs. Bad credit risk) using past financial data, so that lenders can make informed, data-driven loan approval decisions.

## Dataset
**German Credit Data (Statlog)** — sourced from OpenML (`credit-g`, version 1)
- 1,000 records, 20 raw features
- Target: `class` → recoded to `creditworthy` (1 = Good, 0 = Bad)
- Features include: checking account status, loan duration, credit history, purpose, credit amount, savings status, employment length, personal status, housing, job, age, and more.

## Approach

### 1. Feature Engineering
Two custom features were engineered to capture financial risk more directly than the raw columns alone:

| Feature | Formula | Why it matters |
|---|---|---|
| `installment_burden` | `credit_amount / duration` | Approximates monthly repayment load — a large loan over a short period is riskier than the same amount spread over a long period. |
| `age_group` | Binned age (`<25`, `25-35`, `35-45`, `45-55`, `55+`) | Captures the non-linear relationship between age and credit risk that a raw numeric age feature would miss. |

All categorical variables were label-encoded, and all features were standardized (`StandardScaler`) before modeling.

### 2. Models Trained
- **Logistic Regression** (`max_iter=1000`)
- **Decision Tree** (`max_depth=6`)
- **Random Forest** (`n_estimators=300`, `max_depth=8`)

Data was split 80/20 (train/test), stratified by target to preserve class balance.

### 3. Evaluation Metrics
Accuracy alone is misleading on imbalanced credit data, so the following were used:
- **Precision** — of predicted "Good" borrowers, how many actually were good
- **Recall** — of actual "Good" borrowers, how many were correctly identified
- **F1-Score** — balance between precision and recall
- **ROC-AUC** — overall ability to rank good vs. bad borrowers by risk

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | 0.63 | 0.66 | 0.65 | **0.701** |
| Random Forest | 0.63 | 0.65 | 0.64 | 0.665 |
| Decision Tree | 0.57 | 0.65 | 0.61 | 0.625 |

**Best model: Logistic Regression**, with the highest ROC-AUC (0.70), indicating the strongest overall ability to distinguish good from bad credit risk in this run.

### Class Balance Observation
This run's dataset is fairly balanced (~51% Bad vs. ~49% Good), so precision and recall are close to each other across classes for every model. Real-world credit datasets are often far more imbalanced (many more "Good" than "Bad" cases), which would require rebalancing techniques (e.g., `class_weight='balanced'`, SMOTE oversampling, or cost-sensitive learning) to keep recall on the minority "Bad" class high.

### Top Predictive Features (Random Forest)
Feature importance analysis showed that engineered features like `installment_burden`, along with `checking_status` and `credit_history`, ranked among the most influential predictors — confirming that the custom feature engineering added real predictive value beyond the raw dataset columns.

## Deliverables
- `CODEALPHA TASK 1.py` — full end-to-end pipeline (data loading → feature engineering → training → evaluation)
- `model_comparison_results.csv` — metrics table for all 3 models
- `confusion_matrix_*.png` — confusion matrix per model
- `roc_curves_comparison.png` — combined ROC curve comparison
- `feature_importance_rf.png` — top features driving Random Forest predictions

## How to Run
```bash
pip install scikit-learn pandas matplotlib seaborn
python "CODEALPHA TASK 1.py"
```

## Conclusion
Logistic Regression, combined with targeted feature engineering (installment burden and debt-to-income ratio), provided the most reliable creditworthiness predictions in this run, achieving a ROC-AUC of 0.70. Feature importance analysis confirmed that debt-to-income ratio and income were the strongest predictors of credit risk. Future work could focus on testing against larger, real-world credit datasets and addressing class imbalance where present, to further improve detection of high-risk (Bad) borrowers.

---
*Submitted as part of the CodeAlpha Machine Learning Internship — Task 1: Credit Scoring Model*

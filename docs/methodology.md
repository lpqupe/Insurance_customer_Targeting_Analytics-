# Methodology

## 1. Business objective

Rank insurance customers by their likelihood of responding to a policy offer so that a capacity-constrained sales team can contact the strongest prospects first.

## 2. Data preparation

- Preserved the customer identifier separately for ranked business outputs.
- Excluded the identifier from model features because arbitrary IDs do not represent customer behaviour.
- Investigated missing values, duplicates, class balance, distributions, and categorical values.
- Retained legitimate Annual Premium extremes and applied `log1p` to reduce skew.

## 3. Leakage-controlled preprocessing

Numerical standardisation and categorical one-hot encoding were fitted through a `ColumnTransformer` inside each model pipeline. This keeps fitted preprocessing within the training process and applies the same transformation to validation, test, and deployment inputs.

The premium log transformation is deterministic and is reproduced by `prepare_features()` in the Streamlit application before the saved pipeline is called.

## 4. Model development

The project compared Logistic Regression, Decision Tree, Random Forest, and XGBoost. Class weighting or `scale_pos_weight` was used to address target imbalance. Performance was evaluated on unseen data and through cross-validation.

## 5. Evaluation strategy

Accuracy was not treated as the primary metric because a majority-class prediction could appear accurate while failing to identify responders. Evaluation therefore considered:

- Precision, recall, and F1 score.
- ROC-AUC and cross-validation ROC-AUC.
- Response rate at fixed contact percentages.
- Lift and responder capture.
- Threshold trade-offs.
- Campaign profitability and operational capacity.

## 6. Operational decision

XGBoost was selected for its ranking performance. The final workflow sorts customers by predicted probability and selects the top 10,000, with an estimated boundary near 77.5%. Ranking guarantees the sales-capacity requirement even when customers share the same probability.

## 7. Statistical validation

A one-sided two-proportion z-test compared selected and non-selected response rates:

- Null hypothesis: selected customers do not have a higher response rate.
- Alternative hypothesis: selected customers have a higher response rate.
- Significance level: 5%.

The null hypothesis was rejected, supporting the conclusion that model-selected customers respond at a higher rate.

## 8. Delivery

- Joblib persists the complete fitted pipeline and operational configuration.
- Streamlit supports individual and batch prediction.
- Power BI presents campaign performance and customer-priority insights to management.

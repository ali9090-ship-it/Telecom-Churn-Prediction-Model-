# Telecom Customer Churn Prediction

Predicts which telecom customers are likely to stop using the service, so a retention team can decide whom to contact first.

## Summary
- **Data:** 51,047 real, anonymized customers of a US wireless company (Cell2Cell, Duke/Teradata), 58 columns
- **Models compared:** Logistic Regression, Random Forest, XGBoost
- **Best model:** XGBoost, chosen on validation data (test ROC-AUC 0.683)
- **Main finding:** the model gives a moderate risk ranking. It is useful as a starting point, not for automatic decisions.

## Results on unseen test customers
| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 71.0% | 4.0% | 0.621 |
| Random Forest | 71.5% | 2.9% | 0.670 |
| XGBoost | 71.8% | 10.0% | 0.683 |
| XGBoost, recall-focused threshold | 59.0% | 71.2% | 0.683 |

Always predicting "customer stays" gives 71.2% accuracy, so accuracy alone says little here.

The recall-focused setting finds about 71% of churners. About 39% of the customers it flags actually churn, compared with about 29% across the whole dataset.

## Approach
1. Load the data and check its size, churn rate and missing values.
2. Explore churn rate by tenure, handset age, monthly minutes and revenue.
3. Split the data into training (70%), validation (15%) and test (15%) sets.
4. Fill missing values, scale numbers and encode categories inside one pipeline.
5. Train three models and choose the best by validation ROC-AUC.
6. Set the alert threshold on validation data, then report results on the test set.
7. Save the model and rank test customers by churn risk.

## How to run
1. Open [Google Colab](https://colab.research.google.com).
2. Choose **File > Upload notebook** and select `telecom_churn_colab.ipynb`.
3. Click **Runtime > Run all**. The notebook downloads the data automatically.

## Files
| File | Purpose |
|---|---|
| `telecom_churn_colab.ipynb` | Full analysis, training and evaluation |
| `README.md` | Project overview |

## Outputs
- `churn_model.joblib`: the trained model and alert threshold
- `at_risk_customers.csv`: test customers ranked by churn probability

## Limitations
- The data dates from the early 2000s, so behaviour today may differ.
- Churners are over-represented, so predicted probabilities are not real-world churn rates.
- The data is downloaded from a third-party GitHub copy.

## Possible next steps
- Tune model settings with cross-validation.
- Create new features, such as changes in usage over time.
- Explain individual predictions with SHAP.
- Choose the threshold using the cost of a retention offer and the value of a saved customer.

## Tools
Python, pandas, scikit-learn, XGBoost, Matplotlib, Google Colab

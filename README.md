# Customer Churn Prediction

## Problem

Churn means a customer stops using a company's service. In this project, I predict which telecom customers will leave.
Keeping a customer is cheaper than finding a new one, so companies want to know who is about to leave.
A good model can give the company a list of high-risk customers, so the team can contact them early and offer a discount or better service.

## Dataset

- Telco Customer Churn dataset from Kaggle
- 7,043 customers and 21 columns
- Target column: `Churn` (Yes/No)
- About 26.5% of customers churned, so the classes are imbalanced

## Metrics

Accuracy alone is not enough here. A model that always predicts "no churn" would be correct about 73.5% of the time, but it would find zero customers who leave.
So I use:

- **F1 score** (main metric): balances precision and recall
- **ROC-AUC**: how well the model ranks risky customers above safe ones
- **Recall**: how many real churners the model finds

## Decisions log

- I chose F1 as my main metric, with ROC-AUC and recall, because only 26.5% of customers churn and accuracy alone would be misleading.

- TotalCharges had 11 blank values for customers with tenure 0 (new customers). I filled them with 0 because they have not been billed yet.

- I dropped customerID because it has no predictive information.

- "22 rows are identical after dropping customerID, but they have different customer IDs, so they are different customers. I kept them."

- Kept 22 duplicate rows because they have different customer IDs.

- Changed SeniorCitizen to Yes/No to match the other columns.

- Changed "No internet service" and "No phone service" to "No" because that information is already in InternetService and PhoneService.

- Split 80/20 with stratify=y and random_state=42. The test set is locked until the end.

- Baseline (always "no churn"): accuracy 0.735, F1 0, recall 0, ROC-AUC 0.5. This is the floor.

- All preprocessing is inside a Pipeline, so it is fit only on training folds and cannot leak test information.

- I compare models only with stratified 5-fold cross-validation on the training set.

- Logistic Regression beats the baseline: F1 0.593, AUC 0.846 (5-fold CV on the training set).

- Top 3 models are within one std of each other in F1. Random Forest is weaker.

- Recall is low (about 0.54), so I try class_weight="balanced".

- Tuning improved F1 by less than one std, so I treat tuned and untuned models as equal.

- I tested 4 engineered features one at a time with 5-fold CV. 

- None improved F1 by more than the standard deviation (about 0.02), so I did not keep any.

- No engineered feature beat the base by more than the std, so I kept the simple feature set.

- I chose the threshold using out-of-fold predictions on the training set only.

- I chose a threshold of 0.56 using out-of-fold predictions on the training set only. F1 was flat between about 0.5 and 0.65, so the gain over 0.5 is small (about +0.01).

## EDA findings 

- About 26.5% of customers churned.
Month-to-month contracts: 42.7% churn. Two-year contracts: 2.8%.

- Fiber optic internet: 41.9% churn. DSL: 19.0%.

- Electronic check payment: 45.3% churn. Automatic payments: about 15-17%.

- The baseline always predicts "no churn". It is right for the 73.5% who stay, so accuracy is high, but it finds 0 of the customers who leave, so recall and F1 are 0. This is why accuracy alone is misleading for imbalanced data.

- I report the mean and standard deviation of cross-validation scores. The mean shows typical performance, and the standard deviation shows how stable the model is across different parts of the data.

- Logistic Regression, XGBoost and LightGBM scored within one standard deviation of each other, so I treat them as roughly equal. Random Forest was weaker. The simple model was as good as the complex ones.

- Tuning improved F1 by only about 0.003-0.004, less than one standard deviation, so Logistic Regression and XGBoost are effectively tied at F1 ≈ 0.63.

- On the held-out test set, the final model (Logistic Regression, balanced class weights, threshold 0.56) reached F1 0.617, recall 0.746, precision 0.525 and ROC-AUC 0.842, compared with F1 0 for the baseline. The test F1 is within one standard deviation of the cross-validation F1 (0.637), so there is no sign of overfitting.

- Missed churners are mostly customers with one- or two-year contracts, DSL or no internet, and low monthly charges. They do not match the typical churn profile (month-to-month, fiber optic, electronic check, short tenure), and their reason for leaving is probably not captured by the dataset.
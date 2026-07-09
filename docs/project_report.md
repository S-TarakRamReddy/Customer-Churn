# Synent Technologies Task 9: End-to-End Data Science Project Report

## 1. Executive Summary
Customer churn is a critical issue for telecommunications companies, leading to significant revenue loss. This project aims to build an end-to-end data science solution predicting which customers are at high risk of churning, allowing for targeted retention strategies. By deploying a machine learning model via Streamlit, business users can input customer profiles and instantly receive churn probability scores.

## 2. Methodology
### 2.1 Data Collection
The dataset used is the **Telco Customer Churn** dataset, obtained from Kaggle. It contains demographic, account, and service usage information for 7,043 customers across 21 columns.

### 2.2 Data Cleaning and Preprocessing
- **Missing Values**: The `TotalCharges` column contained 11 missing values (empty strings) which were converted to NaN and then removed, as they constitute a negligible portion of the data.
- **Categorical Mapping**: The target variable `Churn` was mapped to `1` (Yes) and `0` (No) for binary classification.
- **Feature Scaling and Encoding**: Utilizing scikit-learn's `ColumnTransformer` and `Pipeline`, numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) were scaled using `StandardScaler`, and categorical variables were one-hot encoded using `OneHotEncoder`.

### 2.3 Exploratory Data Analysis (EDA)
Visual analysis revealed significant patterns:
- **Contracts**: Customers with month-to-month contracts churn at a vastly higher rate than those on one-year or two-year contracts.
- **Tenure**: New customers (tenure < 12 months) are the most vulnerable to churning.
- **Services**: Customers lacking features like Online Security and Tech Support show higher churn tendencies.

### 2.4 Model Selection and Evaluation
A **Random Forest Classifier** was trained and tuned using balanced class weights to handle the slight imbalance in churn classes. 
- **Performance**: The model achieved an accuracy of ~73% and a robust **ROC-AUC score of ~0.83**, indicating strong discriminatory power between churners and retainers.
- **Alternative**: A Logistic Regression model was also tested and showed similar performance, but Random Forest was chosen for the final pipeline to capture non-linear interactions.

## 3. Business Insights and Recommendations
- **Contract Incentives**: The business should proactively offer targeted discounts to month-to-month customers to incentivize switching to annual contracts.
- **Onboarding Programs**: High churn in early tenure implies the need for a stronger onboarding process, ensuring customers experience value quickly.
- **Service Bundling**: Offering "Tech Support" and "Online Security" as free trials could improve retention, as their absence correlates with higher churn.

## 4. Conclusion
This project successfully demonstrates a full Data Science lifecycle—from data ingestion and cleaning to model deployment. The interactive Streamlit dashboard provides a tangible tool for retention teams to assess risk and act before a customer leaves.

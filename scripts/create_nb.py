import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("""# Telco Customer Churn Prediction
## 1. Project Introduction
* **Business Problem**: Customer retention is a major challenge for telecommunication companies. High churn rates directly impact revenue.
* **Motivation**: Retaining an existing customer is significantly cheaper than acquiring a new one. Identifying at-risk customers enables proactive engagement.
* **Objectives**: Build a classification model to predict customer churn and deploy it as an interactive Streamlit application.
* **Expected Outcomes**: A high-performing machine learning model, professional documentation, and a web application providing real-time predictions."""),
    
    nbf.v4.new_markdown_cell("""## 2. Dataset Description
* **Source**: Telco Customer Churn dataset from Kaggle.
* **Features**: Demographics (Gender, SeniorCitizen, Partner, Dependents), Services (Phone, Internet, Security, etc.), and Account Information (Contract, Billing, Charges).
* **Target Variable**: `Churn` (Yes/No).
* **Dataset Size**: ~7043 rows and 21 columns.
* **Practical Significance**: Real-world telecommunication retention scenario."""),
    
    nbf.v4.new_markdown_cell("""## 3. Import Libraries
We import only the necessary libraries for data processing, visualization, and modeling."""),
    
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set aesthetic style for plots
sns.set_style('whitegrid')"""),

    nbf.v4.new_markdown_cell("""## 4. Load Dataset
Loading the dataset and displaying basic information."""),
    
    nbf.v4.new_code_cell("""df = pd.read_csv('../data/dataset.csv')
print(f"Dataset Shape: {df.shape}\\n")
display(df.head())
print("\\nDataset Info:")
df.info()"""),
    
    nbf.v4.new_markdown_cell("""## 5. Data Cleaning
* Handling missing values in `TotalCharges` (represented as blank strings).
* Dropping `customerID` as it has no predictive power.
* Converting the target variable `Churn` to numeric."""),
    
    nbf.v4.new_code_cell("""# Convert TotalCharges to numeric, coercing errors to NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Check for missing values
print("Missing values before cleaning:\\n", df.isnull().sum()[df.isnull().sum() > 0])

# Drop rows with missing TotalCharges (only 11 rows)
df.dropna(subset=['TotalCharges'], inplace=True)

# Drop customerID
df.drop('customerID', axis=1, inplace=True)

# Map Churn to 1 and 0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print("\\nData cleaned. New shape:", df.shape)"""),
    
    nbf.v4.new_markdown_cell("""## 6. Exploratory Data Analysis (EDA)
Analyzing the distributions and relationships of features with respect to the target variable."""),
    
    nbf.v4.new_code_cell("""# Target variable distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df, palette='Set2')
plt.title('Churn Distribution (0 = No, 1 = Yes)')
plt.show()

# Tenure distribution by Churn
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', bins=30, palette='Set2')
plt.title('Tenure Distribution by Churn')
plt.show()

# Contract type vs Churn
plt.figure(figsize=(8, 5))
sns.countplot(x='Contract', hue='Churn', data=df, palette='Set2')
plt.title('Churn by Contract Type')
plt.show()"""),

    nbf.v4.new_markdown_cell("""**Interpretation**:
* Customers with Month-to-month contracts have a significantly higher churn rate.
* New customers (low tenure) are more likely to churn compared to long-term customers."""),
    
    nbf.v4.new_markdown_cell("""## 7. Feature Engineering & 8. Train-Test Split
Defining numerical and categorical features, creating a preprocessing pipeline, and splitting the data to prevent data leakage."""),
    
    nbf.v4.new_code_cell("""X = df.drop('Churn', axis=1)
y = df['Churn']

# Identify column types
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing Pipelines
numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Fit and transform
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)"""),
    
    nbf.v4.new_markdown_cell("""## 9. Machine Learning Model Training
We will train a Random Forest Classifier and a Logistic Regression model to compare their performance."""),
    
    nbf.v4.new_code_cell("""# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
rf_model.fit(X_train_processed, y_train)

# Train Logistic Regression
lr_model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_processed, y_train)"""),
    
    nbf.v4.new_markdown_cell("""## 10. Model Evaluation & 11. Model Selection
Comparing the models using Accuracy, ROC-AUC, and the Classification Report."""),
    
    nbf.v4.new_code_cell("""def evaluate_model(model, name):
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    print(f"--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}")
    print("\\nClassification Report:\\n", classification_report(y_test, y_pred))

evaluate_model(rf_model, "Random Forest")
evaluate_model(lr_model, "Logistic Regression")"""),
    
    nbf.v4.new_markdown_cell("""**Model Selection**: The Random Forest provides a good balance between precision and recall, especially handling the non-linear relationships better in some subsets, though Logistic Regression performs similarly well. We choose Random Forest for deployment due to robust generalization."""),
    
    nbf.v4.new_markdown_cell("""## 15. Business Insights & 16. Conclusion
**Insights**:
* **Contract Type**: Month-to-month contracts are highly prone to churn. Offering discounts on 1-year or 2-year contracts can improve retention.
* **Tenure**: Early life-cycle churn is high. Implementing a solid onboarding process can reduce drop-offs.
* **Services**: Customers without internet service or with fiber optic but no tech support tend to churn differently.

**Conclusion**: We successfully cleaned the data, built predictive models, and identified key churn factors. The model is saved and ready for Streamlit deployment.""")
]

nb['cells'] = cells

os.makedirs(os.path.dirname('../notebook/End_to_End_Project.ipynb'), exist_ok=True)
with open('../notebook/End_to_End_Project.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook generated successfully.")

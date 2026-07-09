# 🎬 Demonstration Video Script

**Target Length:** 1-3 minutes
**Audience:** Hiring Managers, Evaluators, Technical Audience

---

### [0:00 - 0:15] Introduction
*(Camera on you, smiling. Screen showing the GitHub repo README)*

**Speaker:** 
"Hello everyone, I’m Tarak Ram, Data Science Intern at Synent Technologies. Today, I’m excited to walk you through Task 9 of my internship: a complete, end-to-end Data Science project where I predict telecommunications customer churn using Machine Learning."

### [0:15 - 0:35] Business Problem & Dataset
*(Screen switches to the Jupyter Notebook showing the dataset `df.head()`)*

**Speaker:** 
"Customer retention is a massive challenge for telcos. Retaining existing customers is much more cost-effective than acquiring new ones. For this project, I used the Telco Customer Churn dataset from Kaggle, containing over 7,000 records of customer demographics, account features, and service usage."

### [0:35 - 0:55] Data Cleaning & EDA
*(Screen scrolls through EDA plots, focusing on Contract Type vs Churn)*

**Speaker:** 
"During the data cleaning and Exploratory Data Analysis phase, I handled missing values in total charges and mapped categorical features. A critical insight I found was that customers on month-to-month contracts have a drastically higher churn rate compared to those on annual contracts. Early-tenure customers are also highly vulnerable."

### [0:55 - 1:15] Feature Engineering & Model Training
*(Screen shows `train_model.py` and the classification report output)*

**Speaker:** 
"For feature engineering, I built a `ColumnTransformer` pipeline using `StandardScaler` for numeric variables and `OneHotEncoder` for categorical variables. I then trained a Random Forest Classifier with balanced class weights. The model performed exceptionally well, achieving an ROC-AUC score of 0.83, proving its strong ability to distinguish between churners and retainers."

### [1:15 - 1:45] Streamlit Application Demo
*(Screen switches to the live Streamlit Application in the browser)*

**Speaker:** 
"To make these predictions actionable, I deployed the model using a professional Streamlit web app. As you can see, a business user can input customer details using these sidebars—adjusting tenure, contract type, and monthly charges. 
*(Demonstrate changing inputs and clicking Predict)*
When I click predict, the app instantly calculates the risk score, helping retention teams decide if this customer needs a proactive promotional offer."

### [1:45 - 2:00] Conclusion
*(Camera back on you)*

**Speaker:** 
"This project demonstrates the full lifecycle of data science—from raw data to a deployed, value-driven business tool. I’ve ensured the codebase is modular, adheres to PEP-8 standards, and is thoroughly documented. Thank you for watching!"

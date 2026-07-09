# 📊 End-to-End Data Science Project: Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📌 Project Overview
This repository contains an end-to-end Machine Learning project developed for the **Synent Technologies Data Science Internship (Task 9)**. It predicts whether a telecommunications customer is likely to churn based on their demographic, service, and account information. 

The project encompasses the entire Data Science lifecycle, from data ingestion and cleaning to model building, serialization, and deployment via an interactive Streamlit application.

## 🎯 Problem Statement
Customer retention is crucial for telecommunications companies, as acquiring new customers is often significantly more expensive than retaining existing ones. By identifying customers at risk of churning, the company can proactively offer incentives, better support, or tailored plans to retain them.

## 🚀 Objectives
- Build a robust predictive model to classify churn vs. retention.
- Perform comprehensive Exploratory Data Analysis (EDA) to uncover actionable business insights.
- Deploy the model through an intuitive, user-friendly Streamlit web interface.
- Maintain production-quality, modular Python code following PEP-8 standards.

## 💾 Dataset Information
The **Telco Customer Churn** dataset is sourced from Kaggle.
- **Size**: 7,043 rows, 21 columns
- **Features**: Demographics (e.g., Senior Citizen, Partner), Services (e.g., Phone Service, Internet Service), Account (e.g., Contract type, Monthly Charges).
- **Target Variable**: `Churn` (Yes/No)

## 🛠️ Technologies Used
- **Python**: Core programming language.
- **Pandas & NumPy**: Data manipulation and numerical operations.
- **Scikit-Learn**: Machine learning pipelines, preprocessing, and model training.
- **Matplotlib & Seaborn**: Data visualization.
- **Streamlit**: Web application framework.
- **Joblib**: Model serialization.

## ⚙️ Machine Learning Workflow
1. **Data Cleaning**: Handled missing `TotalCharges` values and dropped irrelevant features like `customerID`.
2. **Exploratory Data Analysis**: Analyzed distributions and correlations (e.g., identifying that month-to-month contracts have the highest churn rates).
3. **Feature Engineering**: Scaled numerical features using `StandardScaler` and encoded categorical features using `OneHotEncoder` via a `ColumnTransformer`.
4. **Model Training**: Trained a **Random Forest Classifier** with balanced class weights to handle the minor class imbalance.
5. **Model Evaluation**: The model achieved an accuracy of ~73% and an ROC-AUC score of ~0.83.

## 🖥️ Deployment Instructions
For a detailed guide, please see `docs/deployment_guide.md`.

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/synent-task9-endtoenddatascience-tarak.git
   cd synent-task9-endtoenddatascience-tarak
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage
1. **Train the model**:
   ```bash
   python train_model.py
   ```
   *This generates the `model/trained_model.pkl` and `model/scaler.pkl` artifacts.*

2. **Run the Streamlit App**:
   ```bash
   streamlit run app.py
   ```
   *The app will be accessible at `http://localhost:8501`.*

## 📸 Screenshots

| Home Dashboard | EDA Insights |
|:---:|:---:|
| ![Dashboard](images/dashboard.png) | ![Insights](images/correlation.png) |

| Prediction Form | Prediction Result |
|:---:|:---:|
| ![Form](images/prediction_form.png) | ![Result](images/prediction_example.png) |

## 📂 Repository Structure
```
synent-task9-endtoenddatascience-tarak/
│
├── app.py                      # Streamlit application script
├── train_model.py              # Model training and serialization script
├── predict.py                  # Prediction utility script
├── notebook/
│   └── End_to_End_Project.ipynb # Detailed EDA and modeling notebook
├── model/                      # Serialized ML artifacts
│   ├── trained_model.pkl
│   └── scaler.pkl
├── data/                       # Raw dataset
│   └── dataset.csv
├── docs/                       # Project documentation
│   ├── project_report.md
│   └── deployment_guide.md
├── scripts/                    # Scripts and presentation materials
│   ├── demo_script.md
│   └── linkedin_post.md
├── requirements.txt            # Python dependencies
├── README.md                   # Project README
├── LICENSE                     # MIT License
└── .gitignore                  # Git ignore file
```

## 🔮 Future Improvements
- **Hyperparameter Tuning**: Utilize `GridSearchCV` or `Optuna` for extensive hyperparameter optimization.
- **Advanced Models**: Experiment with XGBoost or LightGBM for potential performance gains.
- **User Authentication**: Add login functionality to the Streamlit app for secure organizational use.

## ✍️ Author
Developed by **Tarak Ram**  
*Synent Technologies Data Science Intern*

# Streamlit Application Deployment Guide

This guide outlines how to run and deploy the **Telco Customer Churn Prediction** Streamlit application.

## 1. Local Setup and Execution

To run the application on your local machine, follow these steps:

### Prerequisites
- Python 3.8+
- Git

### Installation Steps
1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd synent-task9-endtoenddatascience
   ```

2. **Create a virtual environment** (Optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the machine learning model**:
   Before running the app, you need to generate the serialized model files (`trained_model.pkl` and `scaler.pkl`).
   ```bash
   python train_model.py
   ```
   This script will clean the dataset, train a Random Forest model, and save the artifacts in the `model/` directory.

5. **Launch the Streamlit Application**:
   ```bash
   streamlit run app.py
   ```
   The application will automatically open in your default web browser at `http://localhost:8501`.

## 2. Cloud Deployment (Streamlit Community Cloud)

Streamlit Community Cloud provides an easy and free way to deploy your application.

1. **Commit and Push**: Ensure all your files, including `requirements.txt`, are pushed to a public GitHub repository. Do **not** ignore the `model/` directory if you want to skip training on the cloud. If you omit the model, you must ensure `train_model.py` is executed before `app.py` runs, but for simplicity, committing the `.pkl` files is standard for small models.
2. **Sign In**: Go to [Streamlit Community Cloud](https://streamlit.io/cloud) and sign in with your GitHub account.
3. **Deploy App**:
   - Click on **New app**.
   - Select your repository, branch, and specify `app.py` as the main file path.
   - Click **Deploy**.
4. **Access**: Streamlit will provision a server, install dependencies from `requirements.txt`, and provide a public URL to access your app.

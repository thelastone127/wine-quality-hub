# 🍷 Wine Quality Hub - Machine Learning & Web Dashboard

Welcome to the **Wine Quality Hub**! This repository contains optimized machine learning classification models trained on the physicochemical properties of red and white wines, along with a premium, responsive **Streamlit Web Application** for exploring the dataset, analyzing model performance, and predicting wine quality in real-time.

---

## 🌟 Features

*   **Interactive Data Explorer (EDA):** Dynamic tables and charts built with Plotly to visualize wine property distributions, alcohol percentage vs. quality, and a correlation heatmap.
*   **Model Comparison Dashboard:** Side-by-side performance evaluation metrics for 5 classic classification models, including accuracy scores, classification reports, and interactive confusion matrices.
*   **Real-time Quality Predictor:** Input chemical variables using user-friendly sliders and checkboxes to instantly predict wine quality and see the classification rating (Good vs. Bad/Average).
*   **Corrected Machine Learning Pipeline:** Fixed target/data leakage bugs to establish highly reliable, scientifically valid models.

---

## 📂 Repository Contents

*   `app.py`: Standalone Streamlit application containing the dashboard and prediction tool.
*   `logistic_regression.ipynb`: Jupyter notebook for Logistic Regression Classification.
*   `KNN.ipynb`: Jupyter notebook for K-Nearest Neighbors Classification.
*   `SVM.ipynb`: Jupyter notebook for Support Vector Machine Classification.
*   `decision_tree_classification.ipynb`: Jupyter notebook for Decision Tree Classification.
*   `Random_forest.ipynb`: Jupyter notebook for Random Forest Classification.
*   `winequality.csv`: The official dataset containing 6,497 wine samples with red/white color details and chemical attributes.
*   `saved_models/`: Directory housing serialized (`joblib`) pre-trained models, scalers, and encoders.
*   `requirements.txt`: Python dependency list for running the notebooks and web app.
*   `.gitignore`: Prevents tracking cache directories, virtual environments, and notebook checkpoints.

---

## ⚠️ Target Leakage Resolution

In the initial iteration of this project, the training notebooks contained a severe **data leakage bug**. A helper binary column called `good` (representing whether a wine's quality was $\ge 7$) was left inside the input feature matrix `X` when training classifiers to predict multiclass `quality`. 

This meant the models could look directly at whether the wine was classified as "good" to estimate its quality index, resulting in artificially high accuracies.

**How it was fixed in this version:**
1.  Both `quality` and `good` columns were excluded from the input features `X`.
2.  The categorical `color` column was mapped to binary values (`white: 1`, `red: 0`), properly scaled, and preserved as a useful predictor.
3.  All models were re-trained and re-evaluated, yielding the correct, leakage-free accuracy comparisons below.

### Accuracy Comparison

| Classification Algorithm | Accuracy with Leakage (Old) | Clean Accuracy (Current Valid) |
| :--- | :---: | :---: |
| **Random Forest** | 76.0% | **68.2%** |
| **Decision Tree** | 74.0% | 59.8% |
| **Support Vector Machine (SVM)** | 72.0% | 56.4% |
| **Logistic Regression** | 69.0% | 54.2% |
| **K-Nearest Neighbors (KNN)** | 67.0% | 48.6% |

---

## 🚀 Getting Started

To run the Streamlit web app locally:

### 1. Prerequisites
Ensure you have Python 3.9+ installed.

### 2. Clone and Setup
Clone this repository to your local system and navigate to the directory:
```bash
git clone <repository_url>
cd Model_training
```

### 3. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
Launch the dashboard on your local machine:
```bash
streamlit run app.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploying to Streamlit Community Cloud

You can deploy this interactive app to the web for free using the **Streamlit Community Cloud** from your GitHub account:

1.  Push this cleaned repository to a public repository on your **GitHub** account.
2.  Go to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New App**.
3.  Select your repository, branch, and set the main file path to `app.py`.
4.  Click **Deploy**! Your app will be live and interactive in minutes.

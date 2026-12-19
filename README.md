# Customer Churn Prediction Using Logistic Regression

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-77.57%25-brightgreen)

## Project Overview

This project predicts customer churn for a telecommunications company using **Logistic Regression**. By analyzing customer tenure, monthly charges, and contract type, the model classifies whether a customer is likely to leave (`Yes`) or stay (`No`).

## Dataset

* **Name:** Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
* **Source:** [Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
* **Size:** 7,043 customer records × 21 columns (0 missing values, 0 duplicate rows)
* **Class Distribution:** `No` — 5,174 (73.46%) | `Yes` — 1,869 (26.54%)

## Tech Stack

* **Python**
* **Pandas** & **NumPy** (Data manipulation & exploration)
* **Scikit-learn** (Preprocessing, train-test split, Logistic Regression, evaluation)
* **Jupyter Notebook / Google Colab**

## Project Workflow

1. **Data Loading & Exploration:** Loaded the dataset with Pandas and inspected shape (`7043, 21`), data types, missing values, duplicates, descriptive statistics, and target distribution.
2. **Feature & Target Selection:**
   * **Input Features (`X`):** `tenure`, `MonthlyCharges`, and `Contract`
   * **Target (`y`):** `Churn` (`Yes` / `No`)
3. **Train-Test Split:** Split the data into **80% training** and **20% testing** (1,409 test samples) using `stratify=y` and `random_state=42` to preserve class distribution.
4. **Preprocessing:** Applied `OneHotEncoder(sparse_output=False, handle_unknown='ignore')` on `Contract` (fit on training data only, transformed on test data) and concatenated the encoded columns with `tenure` and `MonthlyCharges`.
5. **Model Training & Prediction:** Trained a `LogisticRegression()` classifier on the encoded training set and generated predictions on the test set.
6. **Evaluation:** Assessed performance using Accuracy Score, Confusion Matrix, and Classification Report.

## Selected Features

| Feature | Type | Description |
| :--- | :--- | :--- |
| `tenure` | Numerical | Number of months the customer has stayed with the company |
| `MonthlyCharges` | Numerical | Monthly amount charged to the customer |
| `Contract` | Categorical | Contract term (`Month-to-month`, `One year`, `Two year`) |

## Model Performance

The model achieved **77.57% accuracy** on the test set (`1,409` samples).

| Metric | Result |
| :--- | ---: |
| **Accuracy** | **77.57%** |
| Weighted Precision | 0.76 |
| Weighted Recall | 0.78 |
| Weighted F1-Score | 0.77 |

### Confusion Matrix

| | Predicted No | Predicted Yes |
| :--- | ---: | ---: |
| **Actual No** | 910 | 125 |
| **Actual Yes** | 191 | 183 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **No** | 0.83 | 0.88 | 0.85 | 1,035 |
| **Yes** | 0.59 | 0.49 | 0.54 | 374 |
| **Macro Avg** | 0.71 | 0.68 | 0.69 | 1,409 |
| **Weighted Avg** | 0.76 | 0.78 | 0.77 | 1,409 |

> **Key Takeaway:** The model identifies retained customers (`No`) very well (0.88 recall), while churn recall (`Yes`: 0.49) leaves room for improvement—likely due to class imbalance (73.5% vs. 26.5%) and using only 3 features.

## Project Structure

```text
Customer-Churn-Prediction-using-Logistic-Regression/
├── Customer_Classification.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── README.md

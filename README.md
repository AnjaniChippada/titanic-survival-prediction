# Titanic Survival Prediction using Machine Learning

## Overview

This project implements a machine learning pipeline to predict passenger survival during the Titanic disaster. It demonstrates the complete workflow of a **binary classification problem**, including data preprocessing, feature selection, model training, and evaluation.

The primary objective is to build a clear, interpretable model using historical passenger data and to understand the practical steps involved in applying machine learning to real-world datasets.

---

## Problem Definition

Given passenger attributes such as age, gender, ticket class, and fare, the task is to predict whether a passenger:

* **Survived (1)**
* **Did Not Survive (0)**

This is a supervised learning problem with a binary target variable.

---

## Dataset

* **Source:** Kaggle – *Titanic: Machine Learning from Disaster*
* **File Used:** `train.csv`

The dataset consists of passenger-level records with demographic and travel-related attributes. Each row represents one passenger, and each column represents a specific feature.

---

## Technologies and Tools

* **Language:** Python
* **Libraries:**

  * `pandas` – Data loading and preprocessing
  * `scikit-learn` – Model training, evaluation, and data splitting

---

## Feature Selection

The following features were selected based on relevance and interpretability:

* `Pclass` – Passenger ticket class
* `Sex` – Encoded as numeric values (male → 0, female → 1)
* `Age` – Missing values imputed using mean age
* `Fare` – Ticket fare

**Target Variable:**

* `Survived`

---

## Data Preprocessing

To ensure compatibility with machine learning algorithms:

* Missing values in the `Age` column were filled using the mean age
* Categorical data (`Sex`) was converted into numerical format
* Only relevant features were retained for model training

These steps ensure data consistency and prevent training errors.

---

## Model Implementation

* **Algorithm:** Logistic Regression

Logistic Regression was selected due to its simplicity, interpretability, and suitability for binary classification problems. It provides probabilistic outputs and serves as a strong baseline model.

---

## Model Evaluation

* Data split: **80% training**, **20% testing**
* Evaluation metric: **Accuracy**

**Achieved Accuracy:** ~79%

This performance is consistent with baseline models trained without advanced feature engineering or hyperparameter optimization.

---

## How to Run the Project

1. Ensure the following files are in the same directory:

   * `train.csv`
   * `titanic_survival_prediction.py`

2. Install required dependencies:

   ```bash
   pip install pandas scikit-learn
   ```

3. Execute the script:

   ```bash
   python titanic_survival_prediction.py
   ```

---

## Project Structure

```
Titanic_Project/
├── train.csv
├── titanic_survival_prediction.py
└── README.md
```

---

## Key Takeaways

* Practical experience with data preprocessing and cleaning
* Understanding feature selection for classification tasks
* Implementing and evaluating a machine learning model
* Interpreting model performance metrics

---

## Future Enhancements

* Feature engineering (e.g., family size, passenger titles)
* Experimentation with advanced models (Random Forest, Gradient Boosting)
* Hyperparameter tuning
* Cross-validation for robust evaluation

---

## Notes

This project is intended for **educational and demonstration purposes**, focusing on clarity, correctness, and understanding of the machine learning workflow rather than production deployment.

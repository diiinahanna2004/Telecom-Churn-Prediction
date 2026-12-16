# Telecom Customer Churn Prediction

## Project Overview

A Machine Learning Decision Support System designed to predict telecom customer churn and help businesses identify customers at risk of leaving.

This project was developed collaboratively as part of a Computer Engineering Machine Learning course.

## Technologies

- Python
- Scikit-learn
- Pandas and NumPy
- Matplotlib
- Jupyter Notebook and Google Colab
- Streamlit
- Git and GitHub

## Machine Learning Models

- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Random Forest
- Decision Tree
- Logistic Regression
- Dummy Baseline

## Methodology

- Data preparation and exploratory data analysis.
- Stratified group cross-validation.
- Feature scaling and ANOVA feature selection.
- Hyperparameter tuning.
- Model complexity and performance analysis.
- Out-of-fold evaluation.
- Cost-sensitive evaluation and threshold optimization.

## Model Comparison and Out-of-Fold Evaluation

Six classifiers were evaluated using the same fixed five-fold stratified group cross-validation splits. Out-of-fold predictions and decision scores were generated for all 2,274 training records.

Performance was assessed using confusion matrices, accuracy, precision, recall, F1-score, and ROC-AUC.

| Metric | Best Model | Result |
|---|---|---|
| Accuracy | SVM | 96.00% |
| F1-score | SVM | 86.91% |
| ROC-AUC | Random Forest | 0.9786 |

A cost-sensitive evaluation approach is proposed, assigning false negatives five times the cost of false positives. This ratio represents an illustrative business assumption rather than an empirically measured financial cost.

## Team Contributions

### Dina Nazih Barhoom Hanna

- Project setup and shared experimental foundation.
- Dataset preparation and exploratory data analysis.
- Group-aware data partitioning and cross-validation configuration.
- KNN and SVM implementation and optimization.
- KNN implementation from scratch.
- Feature scaling and ANOVA feature selection experiments.
- Hyperparameter tuning and model complexity analysis.
- Experimental documentation and performance visualization.

### Rama Yaseen

- Decision Tree, Random Forest, and Logistic Regression implementation.
- Model optimization and evaluation.
- Robustness testing.
- Streamlit demonstration application.

## Project Status

Work in Progress.

Final model selection will incorporate threshold optimization before evaluating the selected model on the reserved holdout test set of 571 records.

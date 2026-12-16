# Telecom Customer Churn Prediction

## 1. Project Overview

Telecom Customer Churn Prediction is a Machine Learning Decision Support System designed to predict whether a telecom customer is likely to leave the service.

The system uses historical customer information and machine learning classification models to identify customers at risk of churn. It aims to support businesses in understanding customer behavior and making informed retention decisions.

This project was developed collaboratively as part of a Computer Engineering Machine Learning course.

## 2. Technologies

The project uses the following technologies:

- Python 3.13
- Scikit-learn
- Pandas
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook
- Google Colab
- Streamlit
- Joblib
- Git and GitHub

## 3. Dataset and Evaluation Setup

The project uses a telecom customer churn dataset.

The dataset was investigated and prepared before model development. Data analysis included examining missing values, outliers, class imbalance, and potential data leakage.

### Dataset partitioning

- Training set: 2,274 records.
- Reserved holdout test set: 571 records.
- Random seed: 42.
- Model comparison: Fixed five-fold stratified group cross-validation splits.

The holdout dataset was reserved for final model evaluation. It was not used for model training, model selection, or decision-threshold optimization.

## 4. Machine Learning Models

Six classification approaches were evaluated:

1. Support Vector Machine (SVM)
2. K-Nearest Neighbors (KNN)
3. Random Forest
4. Decision Tree
5. Logistic Regression
6. Dummy Baseline

All models were evaluated using consistent data partitions and cross-validation splits to support a fair comparison.

## 5. Methodology

The project followed a structured machine learning workflow:

1. Dataset preparation and exploratory data analysis.
2. Investigation of missing values, outliers, class imbalance, and potential data leakage.
3. Stratified data partitioning and fixed cross-validation split generation.
4. Feature preprocessing, including imputation, scaling, and categorical encoding.
5. Feature selection and experimentation.
6. Model implementation and hyperparameter tuning.
7. Model complexity analysis.
8. Out-of-fold prediction generation and performance evaluation.
9. Cost-sensitive model comparison.
10. Decision-threshold optimization using training cross-validation predictions.
11. Final model selection.
12. Evaluation on the reserved holdout test set.
13. Robustness testing and failure case analysis.
14. Exporting the final trained pipeline and its metadata.
15. Integration and testing of the Streamlit application.

## 6. Model Comparison and Out-of-Fold Evaluation

The six classifiers were evaluated using the same fixed five-fold stratified group cross-validation splits.

Out-of-fold predictions and decision scores were generated for all 2,274 training records.

Performance was assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices

### Best cross-validation results

| Metric | Best Model | Result |
|---|---|---:|
| Accuracy | SVM | 96.00% |
| F1-score | SVM | 86.91% |
| ROC-AUC | Random Forest | 0.9786 |

Although SVM achieved the strongest accuracy and F1-score, selecting the final model required considering the business cost of different classification errors.

Therefore, cost-sensitive evaluation and decision-threshold optimization were also performed.

## 7. Cost-Sensitive Evaluation and Threshold Optimization

The project used an illustrative business cost assumption:

- False Positive (FP): 1
- False Negative (FN): 5

A false negative represents a customer who actually churns but is incorrectly classified as unlikely to churn.

Under the selected assumption, missing a customer who will churn is considered five times more costly than incorrectly identifying a customer as likely to churn.

These costs are illustrative assumptions and are not empirically measured financial losses.

Decision-threshold optimization was performed using training cross-validation predictions only. The reserved holdout labels were not used for threshold selection.

### Validation error cost after threshold optimization

| Model | Validation Error Cost |
|---|---:|
| KNN | 213 |
| Random Forest | 233 |
| SVM | 242 |
| Decision Tree | 402 |
| Logistic Regression | 603 |

KNN achieved the lowest validation error cost among the evaluated models.

Therefore, KNN was selected as the final model under the project's chosen business cost assumptions.

## 8. Final Selected Model

The selected model is a K-Nearest Neighbors (KNN) machine learning pipeline.

### Model configuration

| Parameter | Value |
|---|---|
| Model | K-Nearest Neighbors |
| Algorithm | Brute |
| Number of neighbors | 7 |
| Distance metric | Manhattan |
| Weighting | Distance |
| Preprocessing | Scaled |
| Decision threshold | 0.28392236888286604 |
| Random state | 42 |

The exported pipeline includes preprocessing operations such as:

- Missing-value imputation.
- Numerical feature scaling.
- Categorical feature encoding.
- KNN classification.

The application uses the decision threshold stored in the model metadata rather than assuming the default classification threshold of 0.5.

### Exported model files

The final trained model is saved at:

`models/final_model.joblib`

Its associated metadata is saved at:

`models/final_model_metadata.json`

The metadata contains the model configuration, feature information, decision threshold, preprocessing information, and evaluation-related settings.

The final model is loaded directly by the Streamlit application. The application does not retrain or modify the exported model.

## 9. Final Holdout Evaluation

The selected KNN model was evaluated on the reserved holdout test set containing 571 records.

### Holdout performance

| Metric | Result |
|---|---:|
| Accuracy | 93.35% |
| Precision | 74.55% |
| Recall | 89.13% |
| F1-score | 81.19% |
| ROC-AUC | 96.88% |
| True Negatives | 451 |
| True Positives | 82 |
| False Positives | 28 |
| False Negatives | 10 |
| Total Error Cost | 78 |

The final holdout evaluation was conducted after model selection and threshold optimization.

The holdout results were not used to retrain the model, select another model, or modify the decision threshold.

## 10. Robustness Testing and Failure Analysis

The selected model was examined under additional robustness scenarios to investigate its behavior under different input conditions.

The experiments included:

- Missing-value scenarios.
- Input noise.
- Distribution shift.

Failure case analysis was also conducted to examine incorrectly classified records and identify patterns that may affect model performance.

These experiments provide additional insight into model behavior. However, artificial perturbation tests cannot guarantee performance under every real-world condition, and observed failure patterns should not be interpreted as proven causal explanations.

## 11. Streamlit Application

The project includes an interactive Streamlit application that allows users to enter customer information and obtain churn predictions using the final trained KNN pipeline.

### Application features

- Customer information input form.
- Ten model input features.
- Integration with the exported final KNN pipeline.
- Automatic application of the optimized decision threshold.
- Display of the model score.
- Display of the final churn classification.
- Clear explanation of the prediction result.

### Customer input features

The application accepts the following features:

1. Call Failure
2. Complaints
3. Subscription Length
4. Charge Amount
5. Seconds of Use
6. Frequency of Use
7. Frequency of SMS
8. Distinct Called Numbers
9. Age Group
10. Tariff Plan

### Prediction interpretation

The application obtains a model score using the KNN pipeline and compares it with the optimized decision threshold.

- If the score is greater than or equal to 0.28392236888286604, the customer is classified as likely to churn.
- If the score is below 0.28392236888286604, the customer is classified as unlikely to churn.

**Important:** The KNN model scores are not calibrated probabilities. They should not be interpreted as exact probabilities of customer churn.

### Running the application

After installing the project dependencies and activating the virtual environment, run:

```powershell
streamlit run app/app.py
```

The application will normally be available at:

`http://localhost:8501`

The Streamlit application was successfully launched and tested with multiple customer inputs.

## 12. Team Contributions

### Dina Nazih Barhoom Hanna

- Project setup and shared experimental foundation.
- Dataset preparation and exploratory data analysis.
- Group-aware data partitioning and cross-validation configuration.
- KNN and SVM implementation and optimization.
- KNN implementation from scratch.
- Feature scaling and ANOVA feature selection experiments.
- Hyperparameter tuning and model complexity analysis.
- Final model selection and decision-threshold optimization.
- Final holdout evaluation.
- Experiment documentation.

### Rama Yaseen

- Decision Tree, Random Forest, and Logistic Regression implementation.
- Model optimization and evaluation.
- Experiment logging and results consolidation.
- Robustness testing and failure case analysis.
- Streamlit demonstration application.
- Project integration.
- Dependency and reproducibility verification.
- Final application integration and testing.

## 13. Project Structure

```text
Telecom-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── models/
│   ├── demo_model.joblib
│   ├── demo_model_metadata.json
│   ├── final_model.joblib
│   └── final_model_metadata.json
│
├── notebooks/
│   ├── 01_Data_Analysis.ipynb
│   ├── 02_KNN_SVM_Experiments.ipynb
│   ├── 03_Rama_Model_Experiments.ipynb
│   └── 04_Final_Model_Selection.ipynb
│
├── results/
│   ├── final/
│   ├── rama/
│   └── consolidated_experiment_log.csv
│
├── consolidate_experiment_logs.py
├── dina_experiment_log.csv
├── requirements.txt
└── README.md
```

## 14. Experiment Logging

Experiment results were recorded throughout the development process.

The original experiment logs were preserved, and a consolidated experiment log was generated to bring the records together in one file.

The consolidated log contains:

- 336 experiment records.
- 36 columns.
- Unique experiment IDs.
- Contributor and source-file information.

The consolidated file is available at:

`results/consolidated_experiment_log.csv`

The consolidation script is available at:

`consolidate_experiment_logs.py`

The original experiment logs were not overwritten during consolidation.

## 15. Reproducibility and Installation

The project dependencies are listed in `requirements.txt`.

The final model was verified to load successfully in a Python 3.13 virtual environment. The installed dependencies were also checked using `pip check`.

### Requirements

- Python 3.13
- pip
- Git

### Environment setup on Windows

Clone the repository:

```powershell
git clone https://github.com/diiinahanna2004/Telecom-Churn-Prediction.git
cd Telecom-Churn-Prediction
```

Create a virtual environment:

```powershell
py -3.13 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify installed dependencies:

```powershell
python -m pip check
```

Run the Streamlit application:

```powershell
streamlit run app/app.py
```

## 16. Limitations

The project has several limitations that should be considered when interpreting its results:

- The false-positive and false-negative cost ratio is an illustrative business assumption rather than a measured financial cost.
- KNN model scores are not calibrated churn probabilities.
- Artificial robustness tests may not represent all real-world data conditions.
- Failure case patterns are descriptive and do not establish causal explanations.
- Model performance may change when applied to new customer populations or future data.
- The final model should be evaluated again if the input data distribution or business environment changes significantly.

## 17. Project Status

**The core machine learning experiments, model comparison, final model selection, decision-threshold optimization, holdout evaluation, robustness testing, and model export are complete.**

The final KNN pipeline and its metadata are available in the `models/` directory.

The Streamlit application has been integrated with the exported final model, launched successfully, and tested with multiple customer inputs.

The original experiment logs have been preserved, and a consolidated experiment log containing 336 records has been generated.

The repository is prepared for final integration review and submission.

---

**Project:** Telecom Customer Churn Prediction
**Course:** Computer Engineering - Machine Learning
**Team Members:** Dina  Hanna and Rama Yaseen
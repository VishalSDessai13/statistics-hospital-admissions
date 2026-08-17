# Predicting Hospital Readmission in Diabetic Patients using Logistic Regression

## Overview
This project builds a logistic regression model to predict whether a patient undergoing diabetes-related treatment will be readmitted to hospital, using 10 years of clinical care data from 130 US hospitals. The goal is to identify which clinical and demographic factors are most associated with readmission risk.

This was completed as a Continuous Assessment (CA1) for the MSc in Data Analytics at National College of Ireland.

## Dataset
- **Source:** [Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository
- **Citation:** Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository.
- **License:** CC BY 4.0
- **Size:** 101,763 patient encounters, 47 features used in this analysis
- **Target variable:** `readmitted` — whether the patient was readmitted (combined "within 30 days" and "after 30 days" into a single positive class)

## Approach

**Data Cleaning & Preprocessing**
- Handled missing values (dropped `weight` due to ~97% missingness; removed rows with missing diagnosis/race data)
- Stripped whitespace inconsistencies across categorical fields
- Converted age ranges to numeric midpoints
- Removed duplicate patient encounters, keeping first occurrence

**Feature Engineering**
- Mapped ICD-9 diagnosis codes into 17 broader clinical categories (e.g. Circulatory, Respiratory, Digestive, Diabetes)
- Created a `numchange` feature counting how many medications had dosage changes
- Created a `nummed` feature counting total medications prescribed
- Built interaction terms (e.g. `num_medications × time_in_hospital`, `age × number_diagnoses`)
- One-hot encoded categorical variables (gender, discharge disposition, admission source, race, diagnosis category)
- Standardized numeric features and removed outliers (z-score > 3)

**Modelling**
- Logistic Regression (scikit-learn), run in two iterations:
  1. Initial model with the full feature set
  2. Refined model after dropping low-impact/redundant features based on coefficient importance
- Applied **SMOTE** to address class imbalance in the target variable
- Evaluated using precision, recall, accuracy, and a precision-recall threshold analysis

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Initial (all features) | 62% | 56% | 16% | 24% |
| Final (refined features + balanced class weighting) | 58% | 47% | 55% | 51% |

The initial model had high accuracy but very poor recall (16%), meaning it missed most actual readmissions. After removing low-impact/multicollinear features, applying L2 regularization, and using `class_weight='balanced'` to handle class imbalance, recall improved to 55% — a large gain in the model's ability to correctly flag patients at risk of readmission, at the cost of some overall accuracy and precision.

**Most influential predictors:** `num_medications`, `age × number_diagnoses` (interaction term), `number_diagnoses`, and `num_medications × numchange` (medication changes).

A precision-recall threshold analysis further showed the trade-off: lowering the classification threshold raised the F1-score for the "Readmitted" class from 0.24 to 0.51, at the cost of dropping overall accuracy from 62% to 58%.

*(See `Statistics_CA1_Report.pdf` for the full written analysis, confusion matrices, and diagnostic plots.)*

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Statistics_CA1.ipynb
```

## Tools & Libraries
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, imbalanced-learn (SMOTE), SciPy

## Repository Structure
```
├── Statistics_CA1.ipynb          # Main analysis and modelling notebook
├── Statistics_CA1_Report.pdf     # Full written report
├── hospitaldata.csv              # Dataset (UCI, CC BY 4.0)
├── requirements.txt              # Python dependencies
└── README.md
```

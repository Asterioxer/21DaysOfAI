# Titanic Survival Prediction Project

## Project Overview
This project implements a machine learning pipeline to predict survival on the Titanic dataset, using advanced feature engineering, multiple model types, scaling, neural networks, and ensemble stacking.

## Directory Structure
```
D1_Titanic_Survival_Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── processed_train.csv
│   ├── processed_y_train.csv
│   ├── processed_test.csv
│   ├── processed_train_scaled.csv
│   └── processed_test_scaled.csv
│
├── models/
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── svm.pkl
│   ├── lightgbm.txt
│   ├── stacking.pkl
│   ├── nn_model.h5
│   └── scaler.pkl
│
├── scripts/
│   ├── preprocess.py
│   ├── scale_features.py
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   ├── train_svm.py
│   ├── train_lightgbm.py
│   ├── train_stacking.py
│   ├── train_nn.py
│   ├── predict_random_forest.py
│   ├── predict_xgboost.py
│   ├── predict_svm.py
│   ├── predict_stacking.py
│
├── outputs/
│   ├── submission_rf.csv
│   ├── submission_xgb.csv
│   ├── submission_svm.csv
│
└── README.md
```

## Steps and Features

### 1. Data Preprocessing and Feature Engineering
- Titles from names, family size, family size bins
- Cabin deck letter extraction
- One-hot encoding, missing value imputation

### 2. Feature Scaling
- Standardized 'Age' and 'Fare' with StandardScaler

### 3. Model Training
- Random Forest, XGBoost, SVM, LightGBM, Neural Network
- Scripts for each model under scripts/

### 4. Stacking Ensemble
- Combined best models for improved accuracy

### 5. Prediction Scripts
- All models have a prediction script for Kaggle submissions

## Usage
Run scripts in this order:
```
python scripts/preprocess.py
python scripts/scale_features.py
python scripts/train_random_forest.py
python scripts/train_xgboost.py
python scripts/train_svm.py
python scripts/train_lightgbm.py
python scripts/train_nn.py
python scripts/train_stacking.py
```

For inference/submission:
```
python scripts/predict_random_forest.py
python scripts/predict_xgboost.py
python scripts/predict_svm.py
python scripts/predict_stacking.py
```

## Results & Notes
- Typical ensemble validation accuracy: ~81–83% (stacking/lightgbm/neural net)
- Going above 85% is not realistic due to dataset limitations

---

Requirements: Python 3.x, pandas, numpy, scikit-learn, xgboost, lightgbm, tensorflow, joblib

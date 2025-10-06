import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

ROOT_DIR = r"C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction"

def main():
    data_dir = os.path.join(ROOT_DIR, 'data')
    model_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(model_dir, exist_ok=True)

    # Load scaled data
    X = pd.read_csv(os.path.join(data_dir, 'processed_train_scaled.csv'))
    y = pd.read_csv(os.path.join(data_dir, 'processed_y_train.csv')).values.ravel()

    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Define base estimators
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    lgbm = LGBMClassifier(n_estimators=200, random_state=42)
    estimators = [('rf', rf), ('lgbm', lgbm)]

    # Define stacking classifier
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5
    )

    stack.fit(X_train, y_train)
    stack_pred = stack.predict(X_val)
    print("Stacking Ensemble Validation Accuracy:", accuracy_score(y_val, stack_pred))

    # Save the stacking model
    joblib.dump(stack, os.path.join(model_dir, 'stacking.pkl'))

if __name__ == '__main__':
    main()

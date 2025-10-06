import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

os.makedirs('./models', exist_ok=True)

def main():
    X = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/processed_train.csv')
    y = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/processed_y_train.csv').values.ravel()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    print('XGBoost Validation Accuracy:', accuracy_score(y_val, y_pred))
    joblib.dump(model, 'C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/models/xgboost.pkl')

if __name__ == '__main__':
    main()

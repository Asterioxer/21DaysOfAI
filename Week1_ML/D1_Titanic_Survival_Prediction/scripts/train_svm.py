import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

os.makedirs('./models', exist_ok=True)

def main():
    X = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/processed_train.csv')
    y = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/processed_y_train.csv').values.ravel()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = SVC(kernel='rbf', C=1, gamma='scale', probability=True, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    print('SVM Validation Accuracy:', accuracy_score(y_val, y_pred))
    joblib.dump(model, 'C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/models/svm.pkl')

if __name__ == '__main__':
    main()

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

ROOT_DIR = r"C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction"

def main():
    data_dir = os.path.join(ROOT_DIR, 'data')
    scaler_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(scaler_dir, exist_ok=True)

    # Load processed data
    X_train = pd.read_csv(os.path.join(data_dir, 'processed_train.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'processed_test.csv'))

    # Identify numeric columns to scale
    num_cols = ['Age', 'Fare']
    scaler = StandardScaler()

    # Fit on train, transform both train and test
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Save scaled data
    X_train.to_csv(os.path.join(data_dir, 'processed_train_scaled.csv'), index=False)
    X_test.to_csv(os.path.join(data_dir, 'processed_test_scaled.csv'), index=False)

    # Save the scaler for future use
    joblib.dump(scaler, os.path.join(scaler_dir, 'scaler.pkl'))
    print("Feature scaling complete. Scaled files and scaler saved.")

if __name__ == '__main__':
    main()

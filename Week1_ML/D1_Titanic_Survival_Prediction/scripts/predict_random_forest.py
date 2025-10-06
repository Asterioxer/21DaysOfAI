import os
import pandas as pd
import joblib

ROOT_DIR = r"C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction"

def main():
    data_dir = os.path.join(ROOT_DIR, "data")
    model_dir = os.path.join(ROOT_DIR, "models")
    output_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    X_test = pd.read_csv(os.path.join(data_dir, "processed_test.csv"))
    test_ids = pd.read_csv(os.path.join(data_dir, "test.csv"))['PassengerId']

    model = joblib.load(os.path.join(model_dir, "random_forest.pkl"))
    preds = model.predict(X_test)

    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': preds
    })
    submission_path = os.path.join(output_dir, "submission_rf.csv")
    submission.to_csv(submission_path, index=False)
    print(f"Random Forest submission saved at {submission_path}")

if __name__ == '__main__':
    main()

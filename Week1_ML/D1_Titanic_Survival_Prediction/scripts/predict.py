import pandas as pd
import joblib

def main():
    X_test = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/processed_test.csv')
    test_ids = pd.read_csv('C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction/data/test.csv')['PassengerId']
    
    # Load model
    model = joblib.load('./models/random_forest.pkl')
    preds = model.predict(X_test)

    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': preds
    })
    submission.to_csv('./outputs/submission_rf.csv', index=False)
    print("Submission file saved: outputs/submission_rf.csv")

if __name__ == '__main__':
    main()

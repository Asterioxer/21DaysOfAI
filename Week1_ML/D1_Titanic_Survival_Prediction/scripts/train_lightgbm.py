import os
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_eval = lgb.Dataset(X_val, y_val, reference=lgb_train)

    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1
    }

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_train, lgb_eval],
        num_boost_round=500,
        callbacks=[lgb.early_stopping(stopping_rounds=30)],
        verbose_eval=50
    )

    val_preds = (model.predict(X_val) >= 0.5).astype(int)
    print("LightGBM Validation Accuracy:", accuracy_score(y_val, val_preds))

    # Save model
    model.save_model(os.path.join(model_dir, 'lightgbm.txt'))

if __name__ == '__main__':
    main()

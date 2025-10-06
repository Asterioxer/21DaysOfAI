import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import tensorflow as tf

ROOT_DIR = r"C:/Users/SOHAM/Desktop/21DaysOfAI/Week1_ML/D1_Titanic_Survival_Prediction"

def main():
    data_dir = os.path.join(ROOT_DIR, 'data')
    model_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(model_dir, exist_ok=True)

    X = pd.read_csv(os.path.join(data_dir, 'processed_train_scaled.csv'))
    y = pd.read_csv(os.path.join(data_dir, 'processed_y_train.csv')).values.ravel()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_val, y_val), verbose=2, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    ])

    val_preds = (model.predict(X_val) >= 0.5).astype(int)
    print("Neural Network Validation Accuracy:", accuracy_score(y_val, val_preds))

    model.save(os.path.join(model_dir, 'nn_model.h5'))

if __name__ == '__main__':
    main()

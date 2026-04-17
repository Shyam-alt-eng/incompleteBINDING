import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from features import extract_all_features
import os

def train_ann():
    print("Loading preprocessed data...")
    if not os.path.exists('data/processed_data.csv'):
        print("Error: processed_data.csv not found. Run preprocess.py first.")
        return

    df = pd.read_csv('data/processed_data.csv')
    
    print("Extracting features...")
    X = extract_all_features(df)
    y = df['Affinity_Log'].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build Model
    print("Building Artificial Neural Network...")
    model = Sequential([
        Dense(512, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dropout(0.2),
        Dense(256, activation='relu'),
        Dropout(0.2),
        Dense(128, activation='relu'),
        Dense(1) # Output layer for regression
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    print("Training ANN (this may take a few minutes)...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=32,
        verbose=1
    )

    # Predictions
    y_pred = model.predict(X_test_scaled).flatten()

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nANN Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Save model and scaler
    if not os.path.exists('models'):
        os.makedirs('models')
    
    model.save('models/ann_model.h5')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("\nModel saved to models/ann_model.h5 and scaler to models/scaler.pkl")

    # Save metrics
    with open('models/metrics_ann.txt', 'w') as f:
        f.write(f"MSE: {mse}\nR2: {r2}")

if __name__ == "__main__":
    train_ann()

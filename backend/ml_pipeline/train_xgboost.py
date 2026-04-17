import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from features import extract_all_features
import os

def train_xgboost():
    print("Loading preprocessed data...")
    if not os.path.exists('data/processed_data.csv'):
        print("Error: processed_data.csv not found. Run preprocess.py first.")
        return

    df = pd.read_csv('data/processed_data.csv')
    
    # Optional: Take a subset if the dataset is too large (Davis is small enough though)
    # df = df.head(1000) 

    print("Extracting features...")
    X = extract_all_features(df)
    y = df['Affinity_Log'].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training XGBoost Regressor...")
    # Hyperparameters from user request
    model = xgb.XGBRegressor(
        n_estimators=1000, # Range 800-2000
        learning_rate=0.03, # Range 0.02-0.05
        max_depth=7,       # Range 6-8
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1 # Use all available cores
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nXGBoost Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Save model
    if not os.path.exists('models'):
        os.makedirs('models')
    
    model.save_model('models/xgboost_model.json')
    print("\nModel saved to models/xgboost_model.json")

    # Save metrics for comparison later
    with open('models/metrics_xgboost.txt', 'w') as f:
        f.write(f"MSE: {mse}\nR2: {r2}")

if __name__ == "__main__":
    train_xgboost()

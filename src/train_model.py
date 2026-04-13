import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import matplotlib.pyplot as plt

# Paths
DATA_PATH = '../data/energy_consumption.csv'
MODEL_DIR = '../models'
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'energy_forecast_model.pkl')
OUTPUT_DIR = '../outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def preprocess_and_train():
    print("Loading datasets...")
    try:
        data = pd.read_csv(DATA_PATH, parse_dates=['Datetime'])
    except FileNotFoundError:
        print("Error: Dataset not found. Please run data_generator.py first.")
        return
    
    # Feature Engineering
    print("Engineering features...")
    data['hour'] = data['Datetime'].dt.hour
    data['dayofweek'] = data['Datetime'].dt.dayofweek
    data['month'] = data['Datetime'].dt.month
    data['is_weekend'] = data['dayofweek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Define features and target
    features = ['hour', 'dayofweek', 'month', 'is_weekend', 'Temperature_C']
    target = 'Energy_kWh'
    
    X = data[features]
    y = data[target]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training MLP Regressor AI Model...")
    # Using MLP Regressor as per the user requirement
    model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42, early_stopping=True)
    model.fit(X_train, y_train)
    
    print("Generating predictions...")
    predictions = model.predict(X_test)
    
    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\n--- Model Performance ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f} kWh")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} kWh")
    print(f"R² Score: {r2:.2f}")
    
    # Save the architecture
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved successfully to {MODEL_PATH}")

    # Generate Actual vs Predicted Plot
    plt.figure(figsize=(15, 5))
    plt.plot(y_test.values[:100], label='Actual Consumption', marker='o')
    plt.plot(predictions[:100], label='Predicted AI Forecast', marker='x')
    plt.title('AI Forecast vs Actual Energy Consumption (Sample 100 hours)')
    plt.xlabel('Hours')
    plt.ylabel('Energy (kWh)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'actual_vs_predicted.png'))
    plt.close()
    print(f"Evaluation plot saved to {os.path.join(OUTPUT_DIR, 'actual_vs_predicted.png')}")

if __name__ == "__main__":
    preprocess_and_train()

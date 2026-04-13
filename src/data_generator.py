import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Target directory for simulated data
DATA_DIR = '../data'
os.makedirs(DATA_DIR, exist_ok=True)
FILE_PATH = os.path.join(DATA_DIR, 'energy_consumption.csv')

def generate_energy_data(days=365):
    """
    Generates realistic hourly energy consumption data based on:
    - Hour of the day (high usage during evening, low at night)
    - Day of the week (lower usage on weekends)
    - Seasonal effects (higher in summer and winter)
    - Temperature variations
    """
    print(f"Generating {days} days of synthetic hourly energy data...")
    
    # Generate timestamp index
    start_date = datetime.now() - timedelta(days=days)
    dates = [start_date + timedelta(hours=i) for i in range(days * 24)]
    
    df = pd.DataFrame({'Datetime': dates})
    
    # Extract temporal features for pattern generation
    df['hour'] = df['Datetime'].dt.hour
    df['dayofweek'] = df['Datetime'].dt.dayofweek
    df['month'] = df['Datetime'].dt.month
    
    # 1. Base consumption patterns (Hour of the day)
    # Assume 0-5am is low, 6am-9am spikes, 10am-5pm steady, 6pm-10pm high, 11pm dips
    hourly_mult = [0.3, 0.25, 0.25, 0.25, 0.3, 0.4, 0.6, 0.8, 0.7, 0.6, 0.65, 0.65, 
                   0.65, 0.65, 0.65, 0.6, 0.7, 0.85, 0.9, 0.95, 0.85, 0.7, 0.5, 0.4]
    
    df['hourly_mult'] = df['hour'].apply(lambda x: hourly_mult[x])
    
    # 2. Day of week patterns (Weekends use less energy in corporate buildings)
    df['day_mult'] = df['dayofweek'].apply(lambda x: 0.7 if x >= 5 else 1.0)
    
    # 3. Seasonal patterns (Summer cooling & Winter heating spikes)
    # Months 1, 2, 11, 12 = Winter. Months 6, 7, 8 = Summer.
    seasonal_mult = {1:1.2, 2:1.15, 3:1.0, 4:0.9, 5:0.95, 6:1.1, 
                     7:1.25, 8:1.2, 9:1.05, 10:0.9, 11:1.05, 12:1.15}
    df['season_mult'] = df['month'].apply(lambda x: seasonal_mult[x])
    
    # 4. Synthesize temperature (Inversely correlated in winter, positively in summer)
    np.random.seed(42)
    # Simple temperature simulation (cyclical + random noise)
    days_from_start = (df['Datetime'] - start_date).dt.total_seconds() / (24*3600)
    base_temp = 20 - 15 * np.cos(2 * np.pi * days_from_start / 365) + 5 * np.sin(2 * np.pi * df['hour'] / 24)
    df['Temperature_C'] = base_temp + np.random.normal(0, 2, len(df))
    
    # 5. Final Energy Calculation (Combinatory)
    # Base load + variations + noise
    base_load_kW = 50 
    
    # Temperature effect: Heating below 15C, Cooling above 22C
    heating = np.maximum(0, 15 - df['Temperature_C']) * 2
    cooling = np.maximum(0, df['Temperature_C'] - 22) * 3
    temp_effect = heating + cooling
    
    raw_energy = (base_load_kW * df['hourly_mult'] * df['day_mult'] * df['season_mult']) + temp_effect
    
    # Add some random noise
    df['Energy_kWh'] = raw_energy + np.random.normal(0, 5, len(df))
    df['Energy_kWh'] = np.maximum(5, df['Energy_kWh']) # No negative energy
    
    # Clean up and format
    output_df = df[['Datetime', 'Temperature_C', 'Energy_kWh']]
    
    # Save to CSV
    output_df.to_csv(FILE_PATH, index=False)
    print(f"Data generation complete! Saved to {FILE_PATH}")
    print(f"Total records: {len(output_df)}")
    
if __name__ == "__main__":
    generate_energy_data(days=365)

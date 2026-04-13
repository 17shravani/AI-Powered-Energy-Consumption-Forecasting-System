import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import os

# Page config
st.set_page_config(page_title="AI Power Forecast", page_icon="⚡", layout="wide")

# Constants
MODEL_PATH = 'models/energy_forecast_model.pkl'
DATA_PATH = 'data/energy_consumption.csv'

# Cache loading to improve performance
@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading model: {e}. Please train the model first.")
        return None

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
        df['Datetime'] = pd.to_datetime(df['Datetime'])
        return df
    except Exception as e:
        return None

# App UI
st.title("⚡ AI-Powered Energy Consumption Forecasting System")
st.markdown("Predict future energy usage using machine learning to optimize grid distribution and reduce costs.")

model = load_model()
df = load_data()

# Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Real-Time Forecast", "📊 Historical Analytics", "🧠 Model Architecture"])

with tab1:
    st.header("Predict Future Energy Demand")
    st.write("Simulate energy consumption by inputting environmental and temporal parameters.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Parameters")
        target_date = st.date_input("Target Date", value=datetime.today())
        target_hour = st.slider("Hour of the Day (0-23)", min_value=0, max_value=23, value=14)
        target_temp = st.slider("Predicted Temperature (°C)", min_value=-10, max_value=45, value=25)
        
        # Calculate derived features
        day_of_week = target_date.weekday()
        month = target_date.month
        is_weekend = 1 if day_of_week >= 5 else 0
        
        st.markdown(f"**Day of Week:** {day_of_week} ({target_date.strftime('%A')})")
        st.markdown(f"**Month:** {month}")
        st.markdown(f"**Is Weekend:** {'Yes' if is_weekend else 'No'}")
        
    with col2:
        st.subheader("AI Prediction Prediction")
        
        if st.button("Generate AI Forecast", type="primary"):
            if model:
                # Features: ['hour', 'dayofweek', 'month', 'is_weekend', 'Temperature_C']
                features = pd.DataFrame([{
                    'hour': target_hour,
                    'dayofweek': day_of_week,
                    'month': month,
                    'is_weekend': is_weekend,
                    'Temperature_C': target_temp
                }])
                
                prediction = model.predict(features)[0]
                
                # Display metric beautifully
                st.metric(label="Predicted Energy Consumption", value=f"{prediction:.2f} kWh", delta="AI Model Output")
                
                # Add contextual advice
                if prediction > 80:
                    st.warning("⚠️ High Consumption Predicted. Recommended Action: Activate peak shaving protocols and notify building management.")
                elif prediction < 30:
                    st.info("✅ Low Consumption Predicted. Ideal time for energy-intensive background tasks.")
                else:
                    st.success("⚡ Normal Consumption Predicted. Operating within standard parameters.")

with tab2:
    st.header("Historical Energy Analytics")
    if df is not None:
        st.write(f"Loaded {len(df)} historical data points.")
        
        # Line chart of recent data
        recent_df = df.tail(168) # Last 7 days
        fig = px.line(recent_df, x='Datetime', y='Energy_kWh', title='Energy Consumption (Last 7 Days)',
                      labels={'Energy_kWh': 'Energy (kWh)', 'Datetime': 'Date & Time'},
                      line_shape='spline', template='plotly_dark')
        st.plotly_chart(fig, use_container_width=True)
        
        # Hourly average
        hourly_avg = df.groupby(df['Datetime'].dt.hour)['Energy_kWh'].mean().reset_index()
        fig2 = px.bar(hourly_avg, x='Datetime', y='Energy_kWh', title='Average Hourly Consumption Pattern',
                      labels={'Energy_kWh': 'Avg Energy (kWh)', 'Datetime': 'Hour of Day'},
                       template='plotly_dark')
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Dataset not found. Please run the data generator script.")

with tab3:
    st.header("System Intelligence Layer")
    
    st.markdown("""
    ### Machine Learning Pipeline
    The system utilizes a **Multi-Layer Perceptron (MLP) Neural Network** to forecast power demand.
    
    **Feature Engineering:**
    - Temporal mapping (Hour, Day of Week, Month)
    - Categorical segmentation (Weekend vs Weekday)
    - Environmental impact (Temperature variance)
    
    **Model Parameters:**
    - Hidden Layers: (128, 64)
    - Max Iterations: 1000
    - Optimization: Adam
    - Performance Metrics: MAE, RMSE, R² (Calculated during training)
    
    This architecture allows the system to learn complex non-linear relationships between human behavioral routines, weather, and power draw, enabling smart grids to balance load effectively.
    """)
    
st.sidebar.markdown("---")
st.sidebar.info("Developed for Smart City & Grid Optimization")

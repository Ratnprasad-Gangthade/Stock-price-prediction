import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import streamlit as st  # ✅ Added for safe warnings

# 1. Download Stock Data
def download_data(ticker, period="1y", interval="1d"):
    data = yf.download(ticker, period=period, interval=interval)
    data.dropna(inplace=True)
    return data

# 2. Train Different ML Models
def train_models(data):
    data = data.copy()
    data['Target'] = data['Close'].shift(-1)
    
    X = data[['Open', 'High', 'Low', 'Close', 'Volume']]
    y = data['Target']
    
    # Drop last row (because shift(-1) creates a NaN at the end)
    X = X.iloc[:-1, :]
    y = y.dropna()

    # 🛡️ Check for empty datasets
    if X.empty or y.empty or len(X) < 2:
        st.warning("⚠️ Not enough data to train the models. Please upload more or different stock data.")
        return None, None

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=100),
        "LinearRegression": LinearRegression(),
        "SVR": SVR(),
        "XGBoost": xgb.XGBRegressor(objective="reg:squarederror", n_estimators=100)
    }
    
    results = {}
    best_model = None
    best_score = float('inf')

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        results[name] = (model, mse)  # Save model along with its MSE

        if mse < best_score:
            best_score = mse
            best_model = model

    return best_model, results

# 3. Predict Future Price
def predict(model, data):
    last_row = data[['Open', 'High', 'Low', 'Close', 'Volume']].iloc[-1].values.reshape(1, -1)
    prediction = model.predict(last_row)
    return prediction[0]

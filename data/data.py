import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

# --- Configuration ---
TICKER = 'SPY'
VOL_WINDOW = 21  # 21-day rolling volatility (approx 1 month)
HORIZON = 5      # Predict 5 days into the future
LOOKBACK = 60    # Use 60 days of history for Transformer

# Directory to save scaler
os.makedirs('models', exist_ok=True)

def fetch_and_prepare_data(ticker, period="10y"):
    """
    Fetches 10 years of data and calculates base volatility
    and the 5-day future average volatility target.
    """
    print(f"Fetching {period} of data for {ticker}...")
    df = yf.download(ticker, period=period, interval="1d")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Calculate Log Returns
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Calculate 21-day Rolling Annualized Realized Volatility
    df['volatility'] = df['log_return'].rolling(window=VOL_WINDOW).std() * np.sqrt(252)
    
    # --- Create the Target Variable ---
    # We want to predict the *average* volatility over the *next* 5 days.
    # We do this by rolling the average and then shifting it *back* 5 days.
    df['target_vol_5d'] = df['volatility'].rolling(window=HORIZON).mean().shift(-HORIZON)
    
    print("Data fetching and base calculation complete.")
    return df

# --- Execute ---
df_base = fetch_and_prepare_data(TICKER)
print("\n--- Base DataFrame (tail) ---")
# print(df_base.tail(10))
print(df_base[['Close', 'volatility', 'target_vol_5d']].tail(10))

def create_xgb_features(df):
    """Engineers features for the XGBoost model."""
    print("\nEngineering features for XGBoost...")
    df_feat = df.copy()
    
    # 1. Lag Features (Volatility)
    lags = [1, 5, 10, 21]
    for lag in lags:
        df_feat[f'vol_lag_{lag}'] = df_feat['volatility'].shift(lag)
        
    # 2. Rolling Features (Volatility)
    windows = [30, 90]
    for w in windows:
        df_feat[f'vol_roll_mean_{w}'] = df_feat['volatility'].rolling(window=w).mean()
        df_feat[f'vol_roll_std_{w}'] = df_feat['volatility'].rolling(window=w).std()
        
    # 3. Technical Indicators (from price data)
    # pandas_ta automatically uses the correct 'Open', 'High', 'Low', 'Close' columns
    df_feat.ta.rsi(length=14, append=True)
    df_feat.ta.macd(fast=12, slow=26, signal=9, append=True)
    df_feat.ta.bbands(length=20, std=2, append=True)
    
    # Clean up column names (pandas_ta adds slashes, etc.)
    df_feat.columns = df_feat.columns.str.replace(r'[^A-Za-z0-9_]+', '', regex=True)
    
    # --- 4. Final Cleanup and Separation ---
    # We drop all rows with NaNs. This happens for two reasons:
    # 1. At the beginning of the dataset (due to rolling windows).
    # 2. At the end of the dataset (due to the target 'shift(-5)').
    print(f"Original shape: {df_feat.shape}")
    df_model = df_feat.dropna()
    print(f"Shape after dropna(): {df_model.shape}")
    
    # Define feature list
    excluded_cols = ['Open', 'High', 'Low', 'Close', 'Close', 'Volume', 'log_return', 'volatility', 'target_vol_5d']
    features = [col for col in df_model.columns if col not in excluded_cols]
    
    X = df_model[features]
    y = df_model['target_vol_5d']
    
    print(f"Created XGBoost data: X shape {X.shape}, y shape {y.shape}")
    return X, y

# --- Execute ---
X_xgb, y_xgb = create_xgb_features(df_base)
print("\n--- XGBoost Feature Names ---")
print(X_xgb.columns.to_list())

def create_sequences(data, lookback, horizon):
    """
    Converts a time series array into a sliding window dataset.
    """
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i:(i + lookback)])
        y.append(data[(i + lookback):(i + lookback + horizon)])
    return np.array(X), np.array(y)

def prepare_tst_data(df, lookback, horizon):
    """
    Scales and windows the volatility data for the PatchTST model.
    """
    print("\nPreparing data for PatchTST...")
    
    # --- 1. Scaling ---
    # We only use rows where volatility is not NaN (from the start)
    vol_series = df['volatility'].dropna().values.reshape(-1, 1)
    
    scaler = MinMaxScaler()
    vol_scaled = scaler.fit_transform(vol_series)
    
    scaler_filename = "models/vol_scaler.pkl"
    joblib.dump(scaler, scaler_filename)
    print(f"Volatility scaler saved to {scaler_filename}")

    # --- 2. Windowing ---
    X, y = create_sequences(vol_scaled, lookback, horizon)
    
    # Reshape for PyTorch (samples, seq_len, features)
    # Our "feature" is just 1 (univariate volatility)
    X = X.reshape(-1, lookback, 1)
    y = y.reshape(-1, horizon, 1)
    
    print(f"Created PatchTST data: X shape {X.shape}, y shape {y.shape}")
    return X, y, scaler

# --- Execute ---
X_tst, y_tst, saved_scaler = prepare_tst_data(df_base, LOOKBACK, HORIZON)

print("\nSplitting data into train/test sets (no shuffle)...")

# --- 1. Split XGBoost Data ---
# We use the standard scikit-learn function but with shuffle=False
X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(
    X_xgb, y_xgb, 
    test_size=0.2, 
    shuffle=False
)

print(f"XGB Train shape: {X_train_xgb.shape}, Test shape: {X_test_xgb.shape}")

# --- 2. Split PatchTST Data ---
# Since X_tst and y_tst are aligned, we can just slice them.
split_idx = int(len(X_tst) * 0.8)

X_train_tst = X_tst[:split_idx]
y_train_tst = y_tst[:split_idx]
X_test_tst = X_tst[split_idx:]
y_test_tst = y_tst[split_idx:]

print(f"TST Train shape: {X_train_tst.shape}, Test shape: {X_test_tst.shape}")

# --- 6. Save Processed Data for Training ---
print("\nSaving datasets to disk...")

# --- A. Save XGBoost Data (as pickle files) ---
# Create a new directory for our clean data
data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

joblib.dump(X_train_xgb, os.path.join(data_dir, "X_train_xgb.pkl"))
joblib.dump(y_train_xgb, os.path.join(data_dir, "y_train_xgb.pkl"))
joblib.dump(X_test_xgb, os.path.join(data_dir, "X_test_xgb.pkl"))
joblib.dump(y_test_xgb, os.path.join(data_dir, "y_test_xgb.pkl"))
print("XGBoost datasets saved as .pkl files in 'data/'")

# --- B. Save PatchTST Data (as a single .npz file) ---
np.savez(
    os.path.join(data_dir, "tst_data.npz"),
    X_train=X_train_tst,
    y_train=y_train_tst,
    X_test=X_test_tst,
    y_test=y_test_tst
)
print("PatchTST datasets saved as 'data/tst_data.npz'")

print("\n--- Data preparation complete. ---")
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import os
import torch

from transformers import PatchTSTForPrediction, PatchTSTConfig

# --- 1. DEFINE CONSTANTS (Must match training) ---
VOL_WINDOW = 21
LOOKBACK = 60    # PatchTST input size
HORIZON = 5      # PatchTST output size

# --- 2. LOAD ALL ARTIFACTS ON STARTUP ---
MODEL_DIR = "models"
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_volatility.joblib")
TST_MODEL_PATH = os.path.join(MODEL_DIR, "transformer_vol.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "vol_scaler.pkl")

print("Loading all model artifacts...")

# --- Artifact 1: Load XGBoost Model ---
try:
    model_xgb = joblib.load(XGB_MODEL_PATH)
    XGB_FEATURES = model_xgb.feature_names_in_
    print(f"XGBoost model loaded. Expecting {len(XGB_FEATURES)} features.")
except Exception as e:
    print(f"Error loading XGBoost model: {e}")
    exit()

# --- Artifact 2: Load Scaler ---
try:
    scaler = joblib.load(SCALER_PATH)
    print("Volatility scaler loaded.")
except Exception as e:
    print(f"Error loading scaler: {e}")
    exit()

# --- Artifact 3: Load PatchTST Model ---
try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # A. Re-create the model architecture EXACTLY as in training
    config = PatchTSTConfig(
        context_length=LOOKBACK,
        prediction_length=HORIZON,
        patch_length=10,
        num_input_channels=1, # Univariate (only volatility)
        d_model=64,
        encoder_layers=3,
        encoder_attention_heads=4,
    )
    model_tst = PatchTSTForPrediction(config)

    # B. Load the saved weights (state_dict)
    model_tst.load_state_dict(torch.load(TST_MODEL_PATH, map_location=device))
    
    # C. Set to evaluation mode and send to device
    model_tst.to(device)
    model_tst.eval()
    print("PatchTST model loaded and set to eval mode.")

except Exception as e:
    print(f"Error loading PatchTST model: {e}")
    exit()


def forecast_volatility_ensemble(ticker: str) -> dict:
    """
    Fetches new data and generates a 5-day ensemble volatility forecast.
    """
    print(f"\n--- Generating ENSEMBLE forecast for {ticker} ---")
    try:
        # --- A. Fetch Latest Data ---
        # We need ~150d for all rolling windows
        df = yf.download(ticker, period="150d", interval="1d")
        if df.empty:
            raise ValueError("No data fetched from yfinance.")
            
        # --- B. FLATTEN COLUMNS ---
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # --- C. RE-CREATE ALL FEATURES ---
        print(f"Fetched {len(df)} rows. Engineering features for both models...")
        df_feat = df.copy()

        # 1. Base Volatility (Used by BOTH models)
        df_feat['log_return'] = np.log(df_feat['Close'] / df_feat['Close'].shift(1))
        df_feat['volatility'] = df_feat['log_return'].rolling(window=VOL_WINDOW).std() * np.sqrt(252)

        # --- PATH A: Prepare XGBoost Input ---
        lags = [1, 5, 10, 21]
        for lag in lags:
            df_feat[f'vol_lag_{lag}'] = df_feat['volatility'].shift(lag)
        windows = [30, 90]
        for w in windows:
            df_feat[f'vol_roll_mean_{w}'] = df_feat['volatility'].rolling(window=w).mean()
            df_feat[f'vol_roll_std_{w}'] = df_feat['volatility'].rolling(window=w).std()
        df_feat.ta.rsi(length=14, append=True)
        df_feat.ta.macd(fast=12, slow=26, signal=9, append=True)
        df_feat.ta.bbands(length=20, std=2, append=True)
        df_feat.columns = df_feat.columns.str.replace(r'[^A-Za-z0-9_]+', '', regex=True)
        
        df_model_xgb = df_feat.dropna()
        if df_model_xgb.empty:
            raise ValueError("Not enough data for XGBoost features.")
        
        X_pred_xgb = df_model_xgb.iloc[[-1]][XGB_FEATURES]

        # --- PATH B: Prepare PatchTST Input ---
        vol_series_recent = df_feat['volatility'].dropna().values
        if len(vol_series_recent) < LOOKBACK:
            raise ValueError(f"Not enough data for PatchTST lookback ({len(vol_series_recent)} < {LOOKBACK}).")

        # 1. Get last {LOOKBACK} points
        last_60_vol = vol_series_recent[-LOOKBACK:].reshape(-1, 1)
        
        # 2. Scale using the *loaded* scaler
        scaled_window = scaler.transform(last_60_vol)
        
        # 3. Reshape for PyTorch: [batch=1, seq_len=60, channels=1]
        input_tensor = torch.tensor(scaled_window, dtype=torch.float32).reshape(1, LOOKBACK, 1).to(device)

        # --- D. MAKE PREDICTIONS ---
        
        # 1. XGBoost Prediction
        pred_xgb = float(model_xgb.predict(X_pred_xgb)[0])

        # 2. PatchTST Prediction
        with torch.no_grad():
            outputs = model_tst(past_values=input_tensor)
            pred_tst_scaled = outputs.prediction_outputs # Shape: [1, 5, 1]

        # 3. Inverse Transform PatchTST prediction
        # Reshape to [5, 1] for the scaler
        pred_tst_scaled_np = pred_tst_scaled.cpu().numpy().reshape(HORIZON, 1)
        pred_tst_orig = scaler.inverse_transform(pred_tst_scaled_np)
        
        # 4. Get the *average* of the 5-day forecast
        pred_tst_avg = float(np.mean(pred_tst_orig))
        
        # --- E. ENSEMBLE ---
        W_XGB = 0.6
        W_TST = 0.4
        final_forecast = (W_XGB * pred_xgb) + (W_TST * pred_tst_avg)
        
        print(f"Forecast successful. Ensemble: {final_forecast:.6f}")
        
        return {
            "ticker": ticker,
            "forecast_date": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            "ensemble_forecast_value": final_forecast,
            "forecast_horizon": f"{HORIZON}-day_average",
            "component_predictions": {
                "xgboost": pred_xgb,
                "transformer": pred_tst_avg
            }
        }

    except Exception as e:
        print(f"Error during forecast for {ticker}: {e}")
        return {
            "ticker": ticker,
            "error": str(e)
        }

# --- 4. Test the Function ---
if __name__ == "__main__":
    import json
    
    # Test with a few tickers
    spy_forecast = forecast_volatility_ensemble("SPY")
    print(json.dumps(spy_forecast, indent=2))

    aapl_forecast = forecast_volatility_ensemble("AAPL")
    print(json.dumps(aapl_forecast, indent=2))

    btc_forecast = forecast_volatility_ensemble("BTC-USD")
    print(json.dumps(btc_forecast, indent=2))
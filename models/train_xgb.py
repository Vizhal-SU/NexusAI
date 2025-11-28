import xgboost as xgb
import joblib
import numpy as np
import os
from sklearn.metrics import mean_squared_error

# Define file paths
DATA_DIR = "data"
MODEL_DIR = "models"
X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train_xgb.pkl")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train_xgb.pkl")
X_TEST_PATH = os.path.join(DATA_DIR, "X_test_xgb.pkl")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test_xgb.pkl")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# --- 1. Load Your Prepared Data ---
print("Loading preprocessed XGBoost data...")
try:
    X_train_xgb = joblib.load(X_TRAIN_PATH)
    y_train_xgb = joblib.load(Y_TRAIN_PATH)
    X_test_xgb = joblib.load(X_TEST_PATH)
    y_test_xgb = joblib.load(Y_TEST_PATH)
except FileNotFoundError:
    print("Error: Data files not found.")
    print("Please run the 'data.py' script first to generate the data.")
    exit()
    
print(f"Loaded X_train shape: {X_train_xgb.shape}")

# --- 2. Define the XGBoost Model ---
print("\nDefining XGBoost model...")
model_xgb = xgb.XGBRegressor(
    n_estimators=1000,         # Max number of trees
    learning_rate=0.01,        # How much to shrink each new tree's contribution
    objective='reg:squarederror', # We are predicting a value, not a class
    n_jobs=-1,                 # Use all available CPU cores
    early_stopping_rounds=50,  # Stop if test RMSE doesn't improve for 50 rounds
    random_state=42            # For reproducible results
)

# --- 3. Train the Model ---
print("Training XGBoost model...")
model_xgb.fit(
    X_train_xgb, y_train_xgb,
    eval_set=[(X_test_xgb, y_test_xgb)], # Watch performance on the test set
    verbose=False  # Set to True if you want to see training progress
)

print("XGBoost training complete.")

# --- 4. Evaluate the Model ---
print("Evaluating model...")
preds_xgb = model_xgb.predict(X_test_xgb)
rmse = np.sqrt(mean_squared_error(y_test_xgb, preds_xgb))

print(f"Test RMSE: {rmse:.6f}")
print(f"Best iteration: {model_xgb.best_iteration}")

# --- 5. Save the Model (Artifact 1) ---

xgb_filename = os.path.join(MODEL_DIR, "xgb_volatility.json")
model_xgb.save_model(xgb_filename)
print(f"\nXGBoost model artifact saved to: {xgb_filename}")

joblib_filename = os.path.join(MODEL_DIR, "xgb_volatility.joblib")
joblib.dump(model_xgb, joblib_filename)
print(f"\nXGBoost model artifact saved to: {joblib_filename}")
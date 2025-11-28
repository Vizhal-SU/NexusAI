import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
# Import the PatchTST model from the transformers library
from transformers import PatchTSTForPrediction, PatchTSTConfig

# --- 1. Define File Paths ---
DATA_PATH = os.path.join("data", "tst_data.npz")
MODEL_DIR = "models"
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "transformer_vol.pth")

# --- 2. Define the Custom Dataset ---
class VolatilityDataset(Dataset):
    """Custom PyTorch Dataset for volatility sequences."""
    def __init__(self, X_data, y_data):
        self.X = torch.tensor(X_data, dtype=torch.float32)
        self.y = torch.tensor(y_data, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# --- 3. Load Data and Create Datasets & DataLoaders ---
print("Loading preprocessed PatchTST data...")
try:
    tst_data = np.load(DATA_PATH)
    X_train_tst = tst_data['X_train']
    y_train_tst = tst_data['y_train']
    X_test_tst = tst_data['X_test']
    y_test_tst = tst_data['y_test']
except FileNotFoundError:
    print(f"Error: Data file not found at {DATA_PATH}. Please run 'data.py' first.")
    exit()

train_dataset = VolatilityDataset(X_train_tst, y_train_tst)
test_dataset = VolatilityDataset(X_test_tst, y_test_tst)

BATCH_SIZE = 32
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
print("Data loading complete.")

# --- 4. Define the PatchTST Model Architecture ---
print("\nDefining PatchTST model architecture...")

# These parameters MUST match your data shapes
LOOKBACK = X_train_tst.shape[1]  # Should be 60
HORIZON = y_train_tst.shape[1]   # Should be 5

# Create a configuration object for the model
config = PatchTSTConfig(
    context_length=LOOKBACK,
    prediction_length=HORIZON,
    patch_length=10,
    num_input_channels=1, # Univariate (only volatility)
    d_model=64, # A smaller model size
    encoder_layers=3,
    encoder_attention_heads=4,
)

# Instantiate the model
model_tst = PatchTSTForPrediction(config)

# --- 5. Define Training Components ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_tst.to(device)
optimizer = optim.Adam(model_tst.parameters(), lr=1e-4)
criterion = nn.MSELoss() # Mean Squared Error is good for regression
num_epochs = 20 # Increase for better performance, but 20 is a good start

print(f"Using device: {device}")

# --- 6. The Training Loop ---
print("\nStarting model training...")
for epoch in range(num_epochs):
    model_tst.train() # Set the model to training mode
    total_train_loss = 0
    
    # Loop over batches from the train_loader
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass: get model predictions
        outputs = model_tst(past_values=X_batch)
        
        # The model outputs a prediction tensor, we need to slice it to match our target shape
        prediction = outputs.prediction_outputs
        
        # Calculate the loss
        loss = criterion(prediction, y_batch)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Update the model's weights
        optimizer.step()
        
        total_train_loss += loss.item()
        
    avg_train_loss = total_train_loss / len(train_loader)

    # --- 7. The Evaluation Loop ---
    model_tst.eval() # Set the model to evaluation mode
    total_test_loss = 0
    with torch.no_grad(): # No need to calculate gradients during evaluation
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model_tst(past_values=X_batch)
            prediction = outputs.prediction_outputs
            loss = criterion(prediction, y_batch)
            total_test_loss += loss.item()
            
    avg_test_loss = total_test_loss / len(test_loader)
    
    print(f"Epoch {epoch+1}/{num_epochs} -> Train Loss: {avg_train_loss:.6f}, Test Loss: {avg_test_loss:.6f}")

print("\nTraining complete.")

# --- 8. Save the Model (Artifact 2) ---
os.makedirs(MODEL_DIR, exist_ok=True)
torch.save(model_tst.state_dict(), MODEL_SAVE_PATH)
print(f"\nPatchTST model artifact saved to: {MODEL_SAVE_PATH}")
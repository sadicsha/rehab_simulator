import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import RehabRecoveryModel

# Custom PyTorch Dataset
class RehabDataset(Dataset):
    def __init__(self, X, y_risk, y_ready, y_rec):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_risk = torch.tensor(y_risk, dtype=torch.long)
        self.y_ready = torch.tensor(y_ready, dtype=torch.float32).unsqueeze(1)
        self.y_rec = torch.tensor(y_rec, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y_risk[idx], self.y_ready[idx], self.y_rec[idx]

def train_model(data_path="rehab_sessions.csv", model_path="rehab_model.pth", meta_path="rehab_meta.pkl"):
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # 1. Feature Engineering & One-Hot Encoding
    # We need to explicitly handle categories to ensure order is fixed.
    injury_categories = ["ACL Tear", "Meniscus Tear", "Knee Replacement", "Stroke Rehab"]
    exercise_categories = ["Leg Extension", "Squat"]
    
    # Create one-hot columns manually to ensure exact column ordering
    for cat in injury_categories:
        df[f"injury_{cat}"] = (df["injury_type"] == cat).astype(float)
        
    for cat in exercise_categories:
        df[f"exercise_{cat}"] = (df["exercise"] == cat).astype(float)
        
    # Numerical feature columns
    num_cols = [
        "age", "weight_kg", "days_since_surgery", "rom_limit_deg", 
        "gravity_scale", "session_rom_deg", "peak_torque_nm", 
        "peak_shear_n", "peak_compression_n"
    ]
    
    # All features
    feature_cols = num_cols + [f"injury_{cat}" for cat in injury_categories] + [f"exercise_{cat}" for cat in exercise_categories]
    
    print("Features selected:", feature_cols)
    
    X = df[feature_cols].values
    y_risk = df["risk_level"].values
    y_ready = df["weight_bearing_ready"].values
    y_rec = df["days_to_recovery"].values
    
    # Split train/test
    X_train, X_test, y_risk_train, y_risk_test, y_ready_train, y_ready_test, y_rec_train, y_rec_test = train_test_split(
        X, y_risk, y_ready, y_rec, test_size=0.2, random_state=42
    )
    
    # Scale numerical features (we fit on training data and transform both)
    # Note: Only scale the numeric part of the features to preserve one-hot structure intact, or scale everything.
    # Standard practice: scaling everything is fine, but scaling only numerical is cleaner. Let's scale everything for ease, or save scale mapping.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the metadata (scaler and feature columns list) for dashboard predictions
    metadata = {
        "scaler": scaler,
        "feature_cols": feature_cols,
        "injury_categories": injury_categories,
        "exercise_categories": exercise_categories,
        "num_cols": num_cols
    }
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Saved preprocessing metadata to {meta_path}")
    
    # Create DataLoaders
    train_dataset = RehabDataset(X_train_scaled, y_risk_train, y_ready_train, y_rec_train)
    test_dataset = RehabDataset(X_test_scaled, y_risk_test, y_ready_test, y_rec_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Initialize Model
    model = RehabRecoveryModel(input_dim=len(feature_cols))
    
    # Multi-task Criteria
    criterion_risk = nn.CrossEntropyLoss()
    criterion_ready = nn.BCEWithLogitsLoss()
    criterion_recovery = nn.MSELoss()
    
    optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    # Training Loop
    epochs = 40
    train_losses = []
    val_losses = []
    
    print("Training model...")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        for batch_x, batch_risk, batch_ready, batch_rec in train_loader:
            optimizer.zero_grad()
            
            risk_out, ready_out, rec_out = model(batch_x)
            
            # Loss calculations
            loss_risk = criterion_risk(risk_out, batch_risk)
            loss_ready = criterion_ready(ready_out, batch_ready)
            loss_recovery = criterion_recovery(rec_out, batch_rec)
            
            # Weighted loss sum: recovery loss (MSE) is scaled down as days can be large (e.g. 100^2 = 10000)
            loss = loss_risk + loss_ready + 0.001 * loss_recovery
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
            
        scheduler.step()
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        risk_correct = 0
        ready_correct = 0
        rec_mae = 0.0
        
        with torch.no_grad():
            for batch_x, batch_risk, batch_ready, batch_rec in test_loader:
                risk_out, ready_out, rec_out = model(batch_x)
                
                loss_risk = criterion_risk(risk_out, batch_risk)
                loss_ready = criterion_ready(ready_out, batch_ready)
                loss_recovery = criterion_recovery(rec_out, batch_rec)
                
                loss = loss_risk + loss_ready + 0.001 * loss_recovery
                val_loss += loss.item() * batch_x.size(0)
                
                # Metrics
                # Risk level class prediction
                risk_pred = torch.argmax(risk_out, dim=1)
                risk_correct += (risk_pred == batch_risk).sum().item()
                
                # Readiness binary prediction
                ready_pred = (torch.sigmoid(ready_out) >= 0.5).float()
                ready_correct += (ready_pred == batch_ready).sum().item()
                
                # Recovery days Mean Absolute Error
                rec_mae += torch.abs(rec_out - batch_rec).sum().item()
                
        val_loss /= len(test_loader.dataset)
        val_losses.append(val_loss)
        
        risk_acc = risk_correct / len(test_loader.dataset)
        ready_acc = ready_correct / len(test_loader.dataset)
        rec_mae /= len(test_loader.dataset)
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Risk Acc: {risk_acc*100:.1f}% | Ready Acc: {ready_acc*100:.1f}% | Recovery MAE: {rec_mae:.1f} days")
            
    # Save Model Weights
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    # Save Loss Plot
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Multi-Task Rehab Simulator Model Training Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("training_loss.png", dpi=150)
    print("Saved training_loss.png")
    
if __name__ == "__main__":
    train_model()

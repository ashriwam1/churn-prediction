# ============================================================
# FILE: src/train_pytorch.py
# PURPOSE: Deep Learning model using PyTorch
# PHASE: 4 - Deep Learning (PyTorch)
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import os

from data_processing import run_full_pipeline

# -------------------------------------------------------
# WHAT: PyTorch is a deep learning framework by Meta
# WHY:  For tabular data, deep learning can capture complex
#       non-linear patterns that classical ML might miss.
#       PyTorch gives full control over model architecture,
#       training loop, and custom loss functions.
# INTERVIEW: 'I built a custom feedforward neural network
#             in PyTorch with batch normalization and dropout
#             to prevent overfitting on this tabular dataset.'
# -------------------------------------------------------

mlflow.set_experiment("customer-churn-pytorch")

# Use GPU if available, else CPU
# INTERVIEW: 'I wrote device-agnostic code so the model
#             trains on GPU if available, else falls back
#             to CPU — standard PyTorch practice.'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Using device: {DEVICE}")


# ============================================================
# MODEL ARCHITECTURE
# ============================================================
class ChurnPredictor(nn.Module):
    """
    WHAT: A feedforward neural network (Multi-Layer Perceptron)
    WHY:  For tabular/structured data, MLP is the standard
          deep learning approach. It learns feature interactions
          automatically without manual feature engineering.

    ARCHITECTURE:
    Input Layer  → input_dim features
    Hidden Layer 1 → 128 neurons + BatchNorm + ReLU + Dropout
    Hidden Layer 2 → 64 neurons  + BatchNorm + ReLU + Dropout
    Hidden Layer 3 → 32 neurons  + ReLU
    Output Layer → 1 neuron + Sigmoid (probability of churn)

    INTERVIEW Q: Why BatchNorm?
    A: 'Batch Normalization normalizes activations within each
        mini-batch, which stabilizes training, allows higher
        learning rates, and acts as a mild regularizer.'

    INTERVIEW Q: Why Dropout?
    A: 'Dropout randomly deactivates neurons during training,
        forcing the network not to rely on any single neuron.
        This reduces overfitting significantly.'

    INTERVIEW Q: Why Sigmoid at the end?
    A: 'Sigmoid squashes the output to [0,1], giving us a
        probability. Since churn is binary, sigmoid + BCE
        loss is the standard choice (vs softmax for multi-class).'
    """

    def __init__(self, input_dim):
        super(ChurnPredictor, self).__init__()

        self.network = nn.Sequential(
            # --- Layer 1 ---
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),           # drop 30% of neurons randomly

            # --- Layer 2 ---
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            # --- Layer 3 ---
            nn.Linear(64, 32),
            nn.ReLU(),

            # --- Output ---
            nn.Linear(32, 1),
            nn.Sigmoid()                 # output = probability of churn
        )

    def forward(self, x):
        return self.network(x)


def prepare_tensors(X_train, X_test, y_train, y_test):
    """Convert numpy arrays to PyTorch tensors"""
    # WHAT: PyTorch works with Tensors, not numpy arrays
    # WHY:  Tensors support GPU acceleration + auto-differentiation
    X_train_t = torch.FloatTensor(X_train).to(DEVICE)
    X_test_t  = torch.FloatTensor(X_test).to(DEVICE)
    y_train_t = torch.FloatTensor(y_train.values).unsqueeze(1).to(DEVICE)
    y_test_t  = torch.FloatTensor(y_test.values).unsqueeze(1).to(DEVICE)
    return X_train_t, X_test_t, y_train_t, y_test_t


def create_dataloaders(X_train_t, y_train_t, batch_size=64):
    """
    WHAT: DataLoader batches data for mini-batch gradient descent
    WHY:  Training on one sample at a time (SGD) is noisy.
          Training on all data at once (batch GD) is slow and
          may overfit. Mini-batches (32-256) balance both.
    INTERVIEW: 'I used DataLoader with batch_size=64 and
                shuffle=True so the model sees data in a
                different order each epoch — prevents memorization.'
    """
    dataset = TensorDataset(X_train_t, y_train_t)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader


def train_model(model, loader, optimizer, criterion, epochs=50):
    """
    WHAT: The training loop — the core of PyTorch
    HOW:
        1. Forward pass → compute predictions
        2. Compute loss → how wrong are we?
        3. Backward pass → compute gradients
        4. Optimizer step → update weights
    INTERVIEW: 'I implemented a custom training loop in PyTorch
                giving full control. I used Adam optimizer for
                adaptive learning rates, and BCELoss since this
                is a binary classification problem.'
    """
    model.train()
    history = {"train_loss": [], "train_acc": []}

    for epoch in range(epochs):
        epoch_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in loader:
            # 1. Zero gradients (prevent accumulation from prev step)
            optimizer.zero_grad()

            # 2. Forward pass
            outputs = model(X_batch)

            # 3. Compute loss
            loss = criterion(outputs, y_batch)

            # 4. Backward pass (compute gradients via autograd)
            loss.backward()

            # 5. Update weights
            optimizer.step()

            # Track metrics
            epoch_loss += loss.item()
            predicted = (outputs >= 0.5).float()
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        avg_loss = epoch_loss / len(loader)
        accuracy = correct / total
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(accuracy)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1:3d}/{epochs}] | Loss: {avg_loss:.4f} | Acc: {accuracy*100:.2f}%")

    return history


def evaluate_pytorch(model, X_test_t, y_test_t):
    """Evaluate the PyTorch model on test data"""
    model.eval()
    with torch.no_grad():   # disable gradient computation for inference
        outputs = model(X_test_t)
        predicted = (outputs >= 0.5).float()
        accuracy = (predicted == y_test_t).float().mean().item()

        # AUC-ROC
        from sklearn.metrics import roc_auc_score
        y_prob = outputs.cpu().numpy()
        y_true = y_test_t.cpu().numpy()
        auc = roc_auc_score(y_true, y_prob)

    print(f"\n  PyTorch Model Results:")
    print(f"  Accuracy : {accuracy*100:.2f}%")
    print(f"  AUC-ROC  : {auc:.4f}")
    return accuracy, auc


def plot_training_history(history):
    """Plot loss and accuracy curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], color="blue")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")

    ax2.plot(history["train_acc"], color="green")
    ax2.set_title("Training Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")

    plt.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig("outputs/plots/pytorch_training_history.png", dpi=150)
    plt.close()
    print("✅ Training history plot saved")


if __name__ == "__main__":
    print("\n🚀 Starting PyTorch Deep Learning Training...")

    X_train, X_test, y_train, y_test, scaler = run_full_pipeline()

    # Prepare tensors
    X_train_t, X_test_t, y_train_t, y_test_t = prepare_tensors(
        X_train, X_test, y_train, y_test
    )

    # Create DataLoader
    loader = create_dataloaders(X_train_t, y_train_t, batch_size=64)

    # Initialize model
    input_dim = X_train.shape[1]
    model = ChurnPredictor(input_dim=input_dim).to(DEVICE)
    print(f"\n📐 Model Architecture:\n{model}")
    print(f"   Total Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss & Optimizer
    criterion = nn.BCELoss()              # Binary Cross Entropy
    optimizer = optim.Adam(               # Adam = adaptive learning rate
        model.parameters(), lr=0.001
    )

    with mlflow.start_run(run_name="PyTorch-DNN"):
        # Train
        print("\n🏋️ Training PyTorch model...")
        history = train_model(model, loader, optimizer, criterion, epochs=50)

        # Evaluate
        accuracy, auc = evaluate_pytorch(model, X_test_t, y_test_t)

        # Log to MLflow
        mlflow.log_param("framework", "PyTorch")
        mlflow.log_param("architecture", "128-64-32-1")
        mlflow.log_param("dropout", 0.3)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("learning_rate", 0.001)
        mlflow.log_param("epochs", 50)
        mlflow.log_param("batch_size", 64)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("auc_roc", auc)
        mlflow.pytorch.log_model(model, "pytorch_model")

    # Plot history
    plot_training_history(history)

    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/pytorch_churn_model.pth")
    print("\n✅ PyTorch model saved → models/pytorch_churn_model.pth")

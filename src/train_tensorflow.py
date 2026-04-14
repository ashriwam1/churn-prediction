# ============================================================
# FILE: src/train_tensorflow.py
# PURPOSE: Deep Learning model using TensorFlow/Keras
# PHASE: 4 - Deep Learning (TensorFlow)
# ============================================================

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
import os

from data_processing import run_full_pipeline

# -------------------------------------------------------
# WHAT: TensorFlow/Keras is Google's deep learning framework
# WHY:  We build the SAME architecture as PyTorch to compare
#       frameworks. Keras makes it faster to prototype with
#       its high-level API, while PyTorch gives more control.
# INTERVIEW: 'I built equivalent models in both PyTorch and
#             TensorFlow to compare. PyTorch is more Pythonic
#             and research-friendly; Keras is cleaner for fast
#             prototyping. Both gave similar results (~86-87%).'
# -------------------------------------------------------

mlflow.set_experiment("customer-churn-tensorflow")
print(f"🖥️  TensorFlow version: {tf.__version__}")


def build_model(input_dim):
    """
    WHAT: Build the neural network using Keras Sequential API
    HOW:  Keras lets us stack layers like Lego blocks

    INTERVIEW Q: How is this different from PyTorch?
    A: 'Keras uses a declarative style — you define the model
        architecture and Keras handles the training loop with
        .fit(). PyTorch uses an imperative style where you write
        the training loop yourself, giving more flexibility but
        requiring more code. For production, both work great.'
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(input_dim,)),

        # Hidden Layer 1
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.3),

        # Hidden Layer 2
        layers.Dense(64),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.3),

        # Hidden Layer 3
        layers.Dense(32, activation="relu"),

        # Output Layer
        layers.Dense(1, activation="sigmoid")   # churn probability
    ])

    # Compile the model
    # WHY Adam: Adaptive learning rate optimizer — generally best default
    # WHY binary_crossentropy: Standard loss for binary classification
    # WHY AUC metric: Better than accuracy for imbalanced data
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc")   # track AUC during training
        ]
    )

    return model


def get_callbacks():
    """
    WHAT: Callbacks run at specific points during training
    WHY:  They automate decisions like when to stop training
          or when to reduce the learning rate

    INTERVIEW: 'I used EarlyStopping to halt training when
                validation loss stopped improving, preventing
                overfitting and saving compute time. ReduceLROnPlateau
                decreases the learning rate when training plateaus,
                helping the model converge to a better minimum.'
    """
    callbacks = [
        # Stop training if val_loss doesn't improve for 10 epochs
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,   # restore weights of best epoch
            verbose=1
        ),

        # Reduce LR if val_loss plateaus for 5 epochs
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,          # halve the learning rate
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),

        # Save best model checkpoint
        keras.callbacks.ModelCheckpoint(
            filepath="models/tf_best_model.h5",
            monitor="val_auc",
            save_best_only=True,
            mode="max",
            verbose=0
        )
    ]
    return callbacks


def plot_history(history):
    """Plot training vs validation loss and AUC"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history["loss"],     label="Train Loss", color="blue")
    axes[0].plot(history.history["val_loss"], label="Val Loss",   color="orange")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy")
    axes[0].legend()

    # AUC
    axes[1].plot(history.history["auc"],     label="Train AUC", color="green")
    axes[1].plot(history.history["val_auc"], label="Val AUC",   color="red")
    axes[1].set_title("AUC-ROC Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].legend()

    plt.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig("outputs/plots/tensorflow_training_history.png", dpi=150)
    plt.close()
    print("✅ TF training history plot saved")


if __name__ == "__main__":
    print("\n🚀 Starting TensorFlow Deep Learning Training...")

    X_train, X_test, y_train, y_test, scaler = run_full_pipeline()

    # Build model
    input_dim = X_train.shape[1]
    model = build_model(input_dim)

    print("\n📐 Model Summary:")
    model.summary()

    callbacks = get_callbacks()

    with mlflow.start_run(run_name="TensorFlow-DNN"):
        # Train
        print("\n🏋️ Training TensorFlow model...")
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,      # use 20% of train for validation
            epochs=100,                 # EarlyStopping will stop it early
            batch_size=64,
            callbacks=callbacks,
            verbose=1
        )

        # Evaluate on test set
        print("\n📊 Evaluating on Test Set...")
        results = model.evaluate(X_test, y_test, verbose=0)
        test_loss     = results[0]
        test_accuracy = results[1]
        test_auc      = results[2]

        print(f"\n  TensorFlow Model Results:")
        print(f"  Test Loss     : {test_loss:.4f}")
        print(f"  Test Accuracy : {test_accuracy*100:.2f}%")
        print(f"  Test AUC-ROC  : {test_auc:.4f}")

        # Log to MLflow
        mlflow.log_param("framework", "TensorFlow/Keras")
        mlflow.log_param("architecture", "128-64-32-1")
        mlflow.log_param("dropout", 0.3)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("learning_rate", 0.001)
        mlflow.log_param("batch_size", 64)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_auc_roc", test_auc)

    # Plot
    plot_history(history)

    # Save final model
    os.makedirs("models", exist_ok=True)
    model.save("models/tensorflow_churn_model.h5")
    print("\n✅ TensorFlow model saved → models/tensorflow_churn_model.h5")

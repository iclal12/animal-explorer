
import random
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.optim import Adam
from tqdm import tqdm

from data_loader import build_dataloaders
from model import create_model


# =====================================
# 1. CONFIGURATION
# =====================================

SEED = 42
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

CHECKPOINT_PATH = MODEL_DIR / "best_resnet18.pth"
HISTORY_PATH = RESULTS_DIR / "training_history.json"
CURVE_PATH = RESULTS_DIR / "training_curves.png"


# =====================================
# 2. REPRODUCIBILITY
# =====================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================
# 3. TRAINING FUNCTION
# =====================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training")

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = total_loss / total

    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# =====================================
# 4. VALIDATION FUNCTION
# =====================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in tqdm(
            loader,
            desc="Validation"
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    val_loss = total_loss / total

    val_accuracy = correct / total

    return val_loss, val_accuracy


# =====================================
# 5. TRAINING CURVES
# =====================================

def save_training_curves(history):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss curve

    axes[0].plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy curve

    axes[1].plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    plt.savefig(CURVE_PATH, dpi=300)

    plt.close()

    print(f"\nTraining curves saved: {CURVE_PATH}")


# =====================================
# 6. MAIN TRAINING PIPELINE
# =====================================

def main():

    set_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("===================================")
    print("ANIMAL EXPLORER - MODEL TRAINING")
    print("===================================")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    # Load datasets

    train_loader, val_loader, test_loader, class_names = (
        build_dataloaders()
    )

    print("\nClasses:", class_names)

    # Create model

    model = create_model(
        num_classes=len(class_names)
    )

    # Loss function

    criterion = nn.CrossEntropyLoss()

    # Optimizer

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0

    # Training loop

    for epoch in range(EPOCHS):

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(f"\nEpoch {epoch + 1} Results")

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")

        # Save best model based on validation accuracy

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_accuracy": best_val_accuracy,
                    "class_names": class_names,
                    "seed": SEED,
                    "config": {
                        "architecture": "ResNet18",
                        "batch_size": 32,
                        "learning_rate": LEARNING_RATE,
                        "optimizer": "Adam",
                        "loss_function": "CrossEntropyLoss",
                        "image_size": 224,
                        "epochs": EPOCHS
                    }
                },
                CHECKPOINT_PATH
            )

            print("Best model checkpoint saved!")

    # Save history

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    # Save plots

    save_training_curves(history)

    print("\n===================================")
    print("TRAINING COMPLETED!")
    print("Best Validation Accuracy:", best_val_accuracy)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("===================================")


if __name__ == "__main__":
    main()

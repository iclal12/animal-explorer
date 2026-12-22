
import json
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader import build_dataloaders


# =====================================
# CONFIGURATION
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_resnet18.pth"

RESULTS_DIR = PROJECT_ROOT / "results"

METRICS_PATH = RESULTS_DIR / "test_metrics.json"
REPORT_PATH = RESULTS_DIR / "classification_report.csv"
MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"


# =====================================
# LOAD BEST MODEL
# =====================================

def load_best_model():

    print("Loading best ResNet18 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation accuracy:",
        checkpoint["best_val_accuracy"]
    )

    print("Model loaded successfully!")

    return model, class_names


# =====================================
# TEST MODEL
# =====================================

def evaluate_model(model, test_loader):

    all_predictions = []
    all_labels = []

    print("\nEvaluating test dataset...")

    model.eval()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    return all_labels, all_predictions


# =====================================
# CALCULATE METRICS
# =====================================

def calculate_metrics(y_true, y_pred, class_names):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")

    # Detailed classification report

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(REPORT_PATH)

    print("\nCLASSIFICATION REPORT")
    print(report_df.round(4))

    # Save main metrics

    metrics = {
        "architecture": "ResNet18",
        "device": str(DEVICE),
        "test_samples": len(y_true),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


# =====================================
# CONFUSION MATRIX
# =====================================

def save_confusion_matrix(y_true, y_pred, class_names):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
        colorbar=False
    )

    ax.set_title("Animal Explorer - Confusion Matrix")

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        MATRIX_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion matrix saved:", MATRIX_PATH)


# =====================================
# MAIN
# =====================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===================================")
    print("ANIMAL EXPLORER - MODEL EVALUATION")
    print("===================================")

    print("Device:", DEVICE)

    # Load test data

    _, _, test_loader, class_names = build_dataloaders()

    # Load best checkpoint

    model, checkpoint_classes = load_best_model()

    assert class_names == checkpoint_classes, (
        "Class order mismatch!"
    )

    # Evaluate

    y_true, y_pred = evaluate_model(
        model,
        test_loader
    )

    # Metrics

    calculate_metrics(
        y_true,
        y_pred,
        class_names
    )

    # Confusion matrix

    save_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    print("\n===================================")
    print("EVALUATION COMPLETED!")
    print("===================================")


if __name__ == "__main__":
    main()

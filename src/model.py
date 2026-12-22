
import torch
import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights


# =====================================
# CONFIGURATION
# =====================================

NUM_CLASSES = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# CREATE RESNET18
# =====================================

def create_model(num_classes=NUM_CLASSES):

    print("Loading pretrained ResNet18...")

    # Load pretrained ImageNet weights
    model = models.resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    # Get the number of input features
    input_features = model.fc.in_features

    # Replace the original classification layer
    model.fc = nn.Linear(
        input_features,
        num_classes
    )

    model = model.to(DEVICE)

    print("ResNet18 successfully loaded!")

    return model


# =====================================
# TEST MODEL
# =====================================

if __name__ == "__main__":

    model = create_model()

    print("\nMODEL INFORMATION")
    print("-------------------------")

    print("Architecture: ResNet18")
    print("Number of classes:", NUM_CLASSES)
    print("Device:", DEVICE)

    # Create a sample batch
    sample = torch.randn(
        2, 3, 224, 224
    ).to(DEVICE)

    # Evaluation mode for testing
    model.eval()

    with torch.no_grad():

        output = model(sample)

    print("Input shape:", sample.shape)

    print("Output shape:", output.shape)

    print("Model device:", next(model.parameters()).device)

    assert output.shape == (2, NUM_CLASSES)

    print("\nMODEL TEST SUCCESSFUL!")

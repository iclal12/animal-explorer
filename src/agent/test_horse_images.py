
from pathlib import Path
import torch
from PIL import Image

from src.agent.nodes import (
    load_trained_model,
    IMAGE_TRANSFORM,
    DEVICE
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HORSE_DIR = PROJECT_ROOT / "dataset" / "images" / "Horse"

# Load trained model
model, class_names = load_trained_model()

# Get first 10 images
images = sorted(HORSE_DIR.glob("*.jpg"))[:10]

print("\nHORSE IMAGE CLASSIFICATION TEST")
print("=" * 50)

with torch.no_grad():

    for image_path in images:

        image = Image.open(image_path).convert("RGB")
        image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(probabilities, dim=1)

        predicted_animal = class_names[predicted_index.item()]
        confidence_value = confidence.item()

        print(
            f"{image_path.name} | "
            f"Prediction: {predicted_animal} | "
            f"Confidence: {confidence_value:.4f}"
        )

print("\nTEST COMPLETED!")

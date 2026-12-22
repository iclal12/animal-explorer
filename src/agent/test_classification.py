
from src.agent.nodes import image_classification_node


# Test image
test_state = {
    "image_path": "dataset/images/Butterfly/00001.jpg",
    "predicted_animal": None,
    "confidence": None,
    "confidence_status": None,
    "retrieved_documents": [],
    "evidence_status": None,
    "report": None,
    "system_status": "started"
}


# Run classification node
result = image_classification_node(test_state)


# Display results
print("\n========== CLASSIFICATION TEST ==========")

print("Expected animal: Butterfly")
print("Predicted animal:", result["predicted_animal"])
print(f"Confidence: {result['confidence']:.4f}")
print("System status:", result["system_status"])

if result["predicted_animal"] == "Butterfly":
    print("\nCLASSIFICATION TEST PASSED!")
else:
    print("\nCLASSIFICATION TEST COMPLETED - PREDICTION MISMATCH")
